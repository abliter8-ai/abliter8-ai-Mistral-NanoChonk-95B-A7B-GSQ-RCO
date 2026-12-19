#!/usr/bin/env python3
"""IP-572/575 v2: Crucible-matched Depth-5 MTP drafter trainer for NemoChonk-Nano.

Preserves `mtp_train.py` untouched and upgrades it for Crucible v0.49.0's verified MTP runtime:
  1. `--fq crucible`: exact runtime quantization rule from `weights.h:274`:
       2D `mtp*` tensor uses q4g32 (sym 4-bit, group 32, bf16 scale) when
       `n % 32 == 0 and k % 512 == 0 and not key.endswith(".gate")`, else int8g32.
       (Notably `mtp_linear` and `wo` are q4g32 in Crucible, whereas Gufo served them int8!)
  2. `--depths 5` with `--dw crucible` (1.0, 0.9, 0.8, 0.7, 0.6) matching Crucible spec=5.
  3. EAGLE-style rollout realism: `--h-noise` adds relative Gaussian jitter to `h_prev`, and
     `--rollout-prob` probabilistically feeds the drafter's own predicted token into depths 2..D.
  4. Full-vocab top-K teacher distillation (`--full-vocab`, default on when `--vocab` is empty or "full")
     with temperature-scaled forward KL + hard CE + `--top2-weight` preserving runner-up probability
     mass for Crucible's 2-branch tree (`tree.h:RankDraft`).
  5. `--train-router-bias` (optional, default off for drop-in 17-tensor DraftOverlay parity; enable
     when loader accepts `mtp_layers.0.router_biases`) and `--train-hot-experts N` (QAT slot for
     top-N routed MTP experts).
  6. Evaluator reports BOTH greedy chain tokens/pass (d1..dD) AND simulated 2-branch tree
     tokens/pass (draft #1 or #2 split match at the root or depth 1..D-1) on held-out sequences.
"""
import argparse, json, math, os, struct, time

import numpy as np
import torch
import torch.nn.functional as F

D, H, HD, NE, TOPK, LAT, FF = 3072, 16, 256, 512, 10, 768, 4096
EPS, SCALE_R, CAP = 1e-5, 3.16, 16.0
CHUNK = 2048
FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])

TRAINABLE = [
    "mtp_linear.weight", "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight",
    "mtp_layers.0.attention_norm.weight", "mtp_layers.0.shortcut_moe_pre_norm.weight", "mtp_layers.0.ffn_norm.weight",
    "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wk.weight", "mtp_layers.0.attention.wv.weight",
    "mtp_layers.0.attention.wo.weight", "mtp_layers.0.gate.weight",
    "mtp_layers.0.routed_expert_down_proj.weight", "mtp_layers.0.routed_expert_up_proj.weight",
    "mtp_layers.0.routed_expert_norm.weight",
    "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight",
]

SERVE_INT8 = ("mtp_linear.weight", "mtp_layers.0.attention.wo.weight")
A_START, A_STOP = {4, 8}, {2, 3, 7, 17}


def crucible_is_q4(key: str, shape) -> bool:
    """Exact rule from Crucible v0.49.0 `engine/model/nemochonk/weights.h:274`."""
    if len(shape) != 2 or not key.startswith("mtp"):
        return False
    n, k = int(shape[0]), int(shape[1])
    stem = key[:-7] if key.endswith(".weight") else key
    return (n % 32 == 0) and (k % 512 == 0) and (not stem.endswith(".gate"))


def depth_weights(depths: int, mode: str):
    if mode == "equal":
        return [1.0] * depths
    if mode == "front":
        return [1.0 if d == 0 else 0.7 ** d for d in range(depths)]
    if mode == "crucible":
        return [max(0.5, 1.0 - 0.1 * d) for d in range(depths)]
    raise ValueError(mode)


def read_safetensors(path, want):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__" or not want(k):
                continue
            s, e = v["data_offsets"]
            f.seek(8 + n + s)
            buf = bytearray(f.read(e - s))
            dt = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "I32": torch.int32}[v["dtype"]]
            out[k] = torch.frombuffer(buf, dtype=dt).reshape(v["shape"]).clone()
    return out


def mxfp4(w, s, nibble_hi_first=False):
    lo, hi = (w >> 4, w & 15) if nibble_hi_first else (w & 15, w >> 4)
    q = torch.stack([lo, hi], -1).reshape(w.shape[0], -1).long()
    v = FP4.to(w.device)[q]
    sc = torch.exp2(s.float() - 127.0).repeat_interleave(32, 1)
    return (v * sc).to(torch.bfloat16)


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)


def act(a):
    return (CAP * torch.tanh(F.relu(a) / CAP)).pow(2)


def assistant_mask(ib):
    out = torch.zeros(ib.shape, dtype=torch.bool)
    for b, row in enumerate(ib.tolist()):
        on = False
        for t, x in enumerate(row):
            if x in A_STOP:
                on = False
            elif x in A_START:
                on = True
                continue
            out[b, t] = on
    return out.to(ib.device)


def crucible_q4(x: torch.Tensor) -> torch.Tensor:
    """Exact group-32 Q4 packer from Crucible v0.49.0 `kernels/g32.h:PackLowGroups<4>` with STE.

    Signed peak (negative on tie), 9 trial denominators 7.00..9.00 (step 0.25),
    round-to-even clamp [-8, 7], refit BF16 scale sum(xq)/sum(q^2), lowest MSE,
    final round with winning BF16 scale.
    """
    xf = x.to(torch.bfloat16).float()
    g = xf.reshape(xf.shape[0], -1, 32)
    abs_g = g.abs()
    amax = abs_g.amax(-1, keepdim=True)
    is_max = abs_g == amax
    # Prefer negative on exact tie (matches `fabsf(v) == fabsf(peak) && v < peak`)
    peak = torch.where(is_max, g, torch.full_like(g, float("inf"))).amin(-1, keepdim=True)
    peak = torch.where(amax > 0, peak, torch.zeros_like(peak))
    has_peak = peak != 0

    best_s = torch.zeros_like(amax)
    best_err = torch.full_like(amax, float("inf"))
    for it in range(9):
        denom = 7.0 + 0.25 * it
        trial = torch.where(has_peak, -peak / denom, torch.ones_like(peak))
        q = torch.round(g / trial).clamp(-8.0, 7.0)
        xy = (g * q).sum(-1, keepdim=True)
        xx = (q * q).sum(-1, keepdim=True)
        s = torch.where(xx != 0, (xy / xx.clamp(min=1e-30)).to(torch.bfloat16).float(), torch.zeros_like(xx))
        mse = (g - q * s).pow(2).sum(-1, keepdim=True)
        better = mse < best_err
        best_s = torch.where(better, s, best_s)
        best_err = torch.where(better, mse, best_err)

    safe_s = torch.where(best_s != 0, best_s, torch.ones_like(best_s))
    q_final = torch.where(best_s != 0, torch.round(g / safe_s).clamp(-8.0, 7.0), torch.zeros_like(g))
    q_deq = (q_final * best_s).reshape_as(x)
    return x + (q_deq - x.float()).detach().to(x.dtype)


def crucible_q8(x: torch.Tensor) -> torch.Tensor:
    """Exact group-64 Q8 packer from Crucible v0.49.0 `kernels/g64.h:PackGroups<false>` with STE."""
    xf = x.to(torch.bfloat16).float()
    g = xf.reshape(xf.shape[0], -1, 64)
    peak = g.abs().amax(-1, keepdim=True)
    scale = (peak / 127.0).to(torch.bfloat16).float()
    q = torch.where(scale != 0, torch.round(g / scale.clamp(min=1e-30)).clamp(-127.0, 127.0), torch.zeros_like(g))
    q_deq = (q * scale).reshape_as(x)
    return x + (q_deq - x.float()).detach().to(x.dtype)


def fake_quant(x, mode):
    """Symmetric group-wise STE fake-quant matching Crucible/Gufo weight formats."""
    if mode == "crucible_q4":
        return crucible_q4(x)
    if mode == "crucible_q8":
        return crucible_q8(x)
    if mode == "int8row":
        sc = x.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
        q = (x / sc).round().clamp(-127, 127) * sc
    elif mode == "q4g32":
        g = x.reshape(x.shape[0], -1, 32)
        sc = (g.abs().amax(-1, keepdim=True) / 7).to(torch.bfloat16).float().clamp(min=1e-12)
        q = ((g / sc).round().clamp(-8, 7) * sc).reshape_as(x)
    elif mode in ("int8g32", "q4from8"):
        g = x.reshape(x.shape[0], -1, 32)
        s8 = (g.abs().amax(-1, keepdim=True) / 127).to(torch.bfloat16).float().clamp(min=1e-12)
        q8 = (g / s8).round().clamp(-127, 127)
        if mode == "q4from8":
            s4 = (q8.abs().amax(-1, keepdim=True) / 7).clamp(min=1e-12)
            q8 = (q8 / s4).round().clamp(-8, 7) * s4
        q = (q8 * s8).reshape_as(x)
    elif mode == "mxfp4":
        # Approximate E2M1 STE for optional hot-expert QAT
        g = x.reshape(x.shape[0], -1, 32)
        amax = g.abs().amax(-1, keepdim=True).clamp(min=1e-12)
        exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 127)
        sc = torch.exp2(exp)
        lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=x.device, dtype=x.dtype)
        u = (g.abs() / sc).clamp(max=6.0)
        idx = (u.unsqueeze(-1) - lut).abs().argmin(-1)
        q = (lut[idx] * g.sign() * sc).reshape_as(x)
    else:
        raise ValueError(mode)
    return x + (q - x).detach()


def add_rel_noise(h, noise_std: float):
    if noise_std <= 0.0:
        return h
    scale = h.float().pow(2).mean(-1, keepdim=True).sqrt() * noise_std
    return (h.float() + torch.randn_like(h.float()) * scale).to(h.dtype)


class Drafter(torch.nn.Module):
    def __init__(self, t, dev, nibble_hi_first=False, train_router_bias=False, hot_experts=()):
        super().__init__()
        self.p = torch.nn.ParameterDict()
        for k in TRAINABLE:
            self.p[k.replace(".", "__")] = torch.nn.Parameter(t[k].to(dev, torch.bfloat16).float())
        bias_t = t["mtp_layers.0.router_biases"].to(dev, torch.float32)
        if train_router_bias:
            self.bias = torch.nn.Parameter(bias_t)
        else:
            self.register_buffer("bias", bias_t)
        self.train_router_bias = train_router_bias
        self.embed = t["tok_embeddings.weight"].to(dev, torch.bfloat16)

        e1 = torch.stack([mxfp4(t[f"mtp_layers.0.experts.{e}.w1.weight"].to(dev),
                                t[f"mtp_layers.0.experts.{e}.w1.weight_scale"].to(dev), nibble_hi_first)
                          for e in range(NE)])
        e2 = torch.stack([mxfp4(t[f"mtp_layers.0.experts.{e}.w2.weight"].to(dev),
                                t[f"mtp_layers.0.experts.{e}.w2.weight_scale"].to(dev), nibble_hi_first)
                          for e in range(NE)])
        self.hot_experts = tuple(sorted(set(int(e) for e in hot_experts)))
        self.register_buffer("e1_base", e1)
        self.register_buffer("e2_base", e2)
        self.hot_e1 = torch.nn.ParameterDict()
        self.hot_e2 = torch.nn.ParameterDict()
        for e in self.hot_experts:
            self.hot_e1[str(e)] = torch.nn.Parameter(e1[e].float().clone())
            self.hot_e2[str(e)] = torch.nn.Parameter(e2[e].float().clone())

        self.fq = "none"
        self.vocab_ids = None
        self.head_v = None

    def w(self, k):
        x = self.p[k.replace(".", "__")]
        if self.fq == "crucible" and x.dim() == 2:
            x = crucible_q4(x) if crucible_is_q4(k, x.shape) else crucible_q8(x)
        elif self.fq == "serve" and x.dim() == 2:
            x = fake_quant(x, "int8g32" if k in SERVE_INT8 else "q4from8")
        elif self.fq != "none" and x.dim() == 2:
            x = fake_quant(x, self.fq)
        return x.to(torch.bfloat16)

    def _expert_w(self, e):
        sk = str(e)
        if sk in self.hot_e1:
            w1 = fake_quant(self.hot_e1[sk], "mxfp4").to(torch.bfloat16)
            w2 = fake_quant(self.hot_e2[sk], "mxfp4").to(torch.bfloat16)
            return w1, w2
        return self.e1_base[e], self.e2_base[e]

    def pre(self, tok, h_prev):
        m = torch.cat([rms(self.embed[tok], self.w("mtp_norm_e.weight")),
                       rms(h_prev, self.w("mtp_norm_h.weight"))], -1)
        return F.linear(m, self.w("mtp_linear.weight"))

    def qkv(self, x):
        a = rms(x, self.w("mtp_layers.0.attention_norm.weight"))
        q = F.linear(a, self.w("mtp_layers.0.attention.wq.weight"))
        k = F.linear(a, self.w("mtp_layers.0.attention.wk.weight"))
        v = F.linear(a, self.w("mtp_layers.0.attention.wv.weight"))
        return q, k, v

    def moe(self, b):
        flat = b.reshape(-1, D)
        logits = F.linear(flat.float(), self.w("mtp_layers.0.gate.weight").float())
        s = torch.sigmoid(logits)
        idx = torch.topk(s + self.bias, TOPK, -1).indices
        wt = s.gather(1, idx)
        wt = wt / wt.sum(-1, keepdim=True) * SCALE_R
        lat = F.linear(flat, self.w("mtp_layers.0.routed_expert_down_proj.weight"))
        fi, fe = idx.reshape(-1), torch.arange(flat.shape[0], device=b.device).repeat_interleave(TOPK)
        fw = wt.reshape(-1)
        order = torch.argsort(fi)
        fi, fe, fw = fi[order], fe[order], fw[order]
        counts = torch.bincount(fi, minlength=NE).tolist()
        xs = lat[fe]
        ys, start = [], 0
        for e, c in enumerate(counts):
            if c:
                w1, w2 = self._expert_w(e)
                ys.append(F.linear(act(F.linear(xs[start:start + c], w1)), w2))
            start += c
        y = torch.cat(ys).float() * fw[:, None]
        out = torch.zeros(lat.shape, dtype=torch.float32, device=b.device).index_add(0, fe, y).to(lat.dtype)
        n = self.w("mtp_layers.0.routed_expert_norm.weight")
        if self.fq == "serve":
            up = self.p["mtp_layers__0__routed_expert_up_proj__weight"] * n.float()[None, :]
            return F.linear(rms(out, torch.ones_like(n)), fake_quant(up, "q4from8").to(torch.bfloat16)).reshape(b.shape)
        r = rms(out, n)
        return F.linear(r, self.w("mtp_layers.0.routed_expert_up_proj.weight")).reshape(b.shape)

    def tail(self, x, b, attn):
        x = x + F.linear(attn, self.w("mtp_layers.0.attention.wo.weight"))
        f = rms(x, self.w("mtp_layers.0.ffn_norm.weight"))
        sh = F.linear(act(F.linear(f, self.w("mtp_layers.0.shared_experts.w1.weight"))),
                      self.w("mtp_layers.0.shared_experts.w2.weight"))
        x = x + self.moe(b) + sh
        return rms(x, self.w("mtp_norm.weight"))

    def draft_logits(self, mh):
        return F.linear(mh, self.head_v)

    def forward(self, tok1, h1, chain_toks, h_noise=0.0, rollout_prob=0.0):
        """Depth-1..D forward with optional relative noise on h_prev and mixed teacher/self rollout."""
        B, T = tok1.shape
        x = self.pre(tok1, add_rel_noise(h1, h_noise))
        b = rms(x, self.w("mtp_layers.0.shortcut_moe_pre_norm.weight"))
        q, k, v = self.qkv(x)
        qh = q.view(B, T, H, HD).transpose(1, 2)
        K1, V1 = k.view(B, 1, T, HD), v.view(B, 1, T, HD)
        o = F.scaled_dot_product_attention(qh, K1.expand(B, H, T, HD), V1.expand(B, H, T, HD),
                                           is_causal=True, scale=HD ** -0.5)
        mh = self.tail(x, b, o.transpose(1, 2).reshape(B, T, H * HD))
        outs = [mh]
        ck, cv = [], []
        causal = torch.ones(T, T, dtype=torch.bool, device=tok1.device).tril()
        eye = torch.eye(T, dtype=torch.bool, device=tok1.device)
        for d, tok in enumerate(chain_toks):
            if tok is None:
                pred = self.draft_logits(mh).argmax(-1)
                tok = pred if self.vocab_ids is None else self.vocab_ids[pred]
            elif rollout_prob > 0.0 and self.training:
                with torch.no_grad():
                    pred = self.draft_logits(mh).argmax(-1)
                    ptok = pred if self.vocab_ids is None else self.vocab_ids[pred]
                    use_self = torch.rand_like(tok, dtype=torch.float32) < rollout_prob
                    tok = torch.where(use_self, ptok, tok)
            h_in = add_rel_noise(mh, h_noise)
            x = self.pre(tok, h_in)
            b = rms(x, self.w("mtp_layers.0.shortcut_moe_pre_norm.weight"))
            q, k, v = self.qkv(x)
            ck.append(k.view(B, 1, T, HD))
            cv.append(v.view(B, 1, T, HD))
            Kc = torch.cat([K1] + ck, 2).expand(B, H, T * (d + 2), HD)
            Vc = torch.cat([V1] + cv, 2).expand(B, H, T * (d + 2), HD)
            mask = torch.cat([causal] + [eye] * (d + 1), 1)
            o = F.scaled_dot_product_attention(q.view(B, T, H, HD).transpose(1, 2), Kc, Vc,
                                               attn_mask=mask, scale=HD ** -0.5)
            mh = self.tail(x, b, o.transpose(1, 2).reshape(B, T, H * HD))
            outs.append(mh)
        return outs


def teacher_topk(h, head_full, topk: int, tau: float):
    """Full-vocab teacher argmax + top-K indices and normalized probs (temperature tau)."""
    labs, tk_idx, tk_p = [], [], []
    for r in range(h.shape[0]):
        lf = F.linear(h[r], head_full)
        vals, idx = torch.topk(lf.float(), topk, dim=-1)
        labs.append(idx[:, 0])
        tk_idx.append(idx)
        tk_p.append(torch.softmax(vals / tau, dim=-1).to(torch.bfloat16))
        del lf
    return torch.stack(labs), torch.stack(tk_idx), torch.stack(tk_p).float()


def teacher_vocab(h, head_full, vocab_ids, vpos, tau: float):
    labs, pvs = [], []
    for r in range(h.shape[0]):
        lf = F.linear(h[r], head_full)
        labs.append(lf.argmax(-1))
        pvs.append(torch.softmax(lf[:, vocab_ids].float() / tau, -1).to(torch.bfloat16))
        del lf
    lab = torch.stack(labs)
    return lab, torch.stack(pvs).float(), vpos[lab]


def save(model, out, step, score, tree_score, base, include_bias=False):
    from safetensors.torch import save_file
    os.makedirs(out, exist_ok=True)
    sd = {k: (model.p[k.replace(".", "__")].to(torch.bfloat16) if model.fq in ("serve", "crucible") else model.w(k)).detach().contiguous().cpu()
          for k in TRAINABLE}
    if include_bias:
        sd["mtp_layers.0.router_biases"] = model.bias.detach().to(torch.float32).contiguous().cpu()
    for e in model.hot_experts:
        sd[f"mtp_layers.0.experts.{e}.w1.weight_bf16"] = fake_quant(model.hot_e1[str(e)], "mxfp4").to(torch.bfloat16).detach().contiguous().cpu()
        sd[f"mtp_layers.0.experts.{e}.w2.weight_bf16"] = fake_quant(model.hot_e2[str(e)], "mxfp4").to(torch.bfloat16).detach().contiguous().cpu()
    save_file(sd, os.path.join(out, "mtp-overlay.safetensors"),
              metadata={"step": str(step), "tokens_per_step_chain": f"{score:.4f}",
                        "tokens_per_step_tree2": f"{tree_score:.4f}", "base": f"{base:.4f}",
                        "fq": model.fq, "n_tensors": str(len(sd))})


def _full_vocab_loss_chunk(mh_c, idx_c, p_c, tl_c, head_w, tau, kl_w, ce_w, top2_w):
    logits = F.linear(mh_c, head_w).float()
    lp = torch.log_softmax(logits / tau, dim=-1)
    lp_tk = lp.gather(-1, idx_c)
    soft = -(p_c * lp_tk).sum(-1)
    hard = -lp.gather(-1, tl_c.clamp(min=0)[..., None]).squeeze(-1)
    total = kl_w * soft.sum() + ce_w * hard.sum()
    if top2_w > 0.0:
        total = total + top2_w * (-lp_tk[..., 1] * p_c[..., 1]).sum()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", default="full", help="'full' (default, Crucible full-vocab) or path to vocab.txt")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--depths", type=int, default=5)
    ap.add_argument("--dw", default="crucible", choices=["crucible", "front", "equal"])
    ap.add_argument("--topk", type=int, default=64, help="teacher top-K distillation targets in --vocab full mode")
    ap.add_argument("--tau", type=float, default=1.0, help="distillation softmax temperature")
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--ce", type=float, default=0.35)
    ap.add_argument("--top2-weight", type=float, default=0.25, help="extra weight on runner-up token for 2-branch tree")
    ap.add_argument("--h-noise", type=float, default=0.02, help="relative Gaussian noise std on h_prev")
    ap.add_argument("--rollout-prob", type=float, default=0.35, help="prob of feeding own argmax at depths 2..D")
    ap.add_argument("--train-router-bias", action="store_true", help="unfreeze mtp_layers.0.router_biases (adds 18th tensor)")
    ap.add_argument("--save-router-bias", action="store_true", help="include router_biases in safetensors overlay")
    ap.add_argument("--train-hot-experts", type=int, default=0, help="unfreeze top-N MTP experts from --hot-experts-file")
    ap.add_argument("--hot-experts-file", default="")
    ap.add_argument("--holdout", type=float, default=0.03)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-all", action="store_true")
    ap.add_argument("--gen-hold-mod", type=int, default=0)
    ap.add_argument("--gen-eval-only", action="store_true")
    ap.add_argument("--public-set", default="public")
    ap.add_argument("--drop-public", default="")
    ap.add_argument("--nibble-hi-first", action="store_true")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--hold-ranges", default="")
    ap.add_argument("--guard", type=int, default=4)
    ap.add_argument("--sets", default="train")
    ap.add_argument("--init", default="")
    ap.add_argument("--fq", default="crucible", choices=["none", "int8row", "q4g32", "serve", "crucible"])
    ap.add_argument("--gen", default="")
    ap.add_argument("--gen-ctx", type=int, default=4096)
    ap.add_argument("--raw-amask", action="store_true")
    ap.add_argument("--ckpt-epochs", type=float, default=0)
    a = ap.parse_args()

    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def say(*m):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in m)
        print(s, flush=True); log.write(s + "\n"); log.flush()

    hot_exp = ()
    if a.train_hot_experts > 0:
        assert a.hot_experts_file, "--hot-experts-file required with --train-hot-experts"
        hot_list = json.loads(open(a.hot_experts_file).read())
        hot_exp = tuple(hot_list[:a.train_hot_experts])

    t = read_safetensors(os.path.join(a.data, "weights.safetensors"), lambda k: True)
    model = Drafter(t, dev, a.nibble_hi_first, train_router_bias=a.train_router_bias, hot_experts=hot_exp)
    model.fq = a.fq
    if a.init:
        from safetensors.torch import load_file
        for k, v in load_file(a.init).items():
            pk = k.replace(".", "__")
            if pk in model.p:
                model.p[pk].data.copy_(v.to(dev).float())
            elif k == "mtp_layers.0.router_biases":
                model.bias.data.copy_(v.to(dev).float())

    head_full = t["output.weight"].to(dev, torch.bfloat16)
    full_vocab = (not a.vocab) or (a.vocab == "full")
    if full_vocab:
        vocab_ids, vpos = None, None
        model.vocab_ids = None
        model.head_v = head_full
        say(f"vocab mode: FULL ({head_full.shape[0]}) topk={a.topk}")
    else:
        vocab = [int(x) for x in open(a.vocab).read().split()]
        vocab_ids = torch.tensor(vocab, device=dev)
        vpos = torch.full((head_full.shape[0],), -1, dtype=torch.long, device=dev)
        vpos[vocab_ids] = torch.arange(len(vocab), device=dev)
        model.vocab_ids = vocab_ids
        model.head_v = head_full[vocab_ids].contiguous()
        if a.fq == "serve":
            model.head_v = fake_quant(model.head_v.float(), "q4from8").to(torch.bfloat16)
        say(f"vocab mode: SHORTLIST ({len(vocab)})")
    del t

    parts, seqs = [], []
    for sname in filter(None, a.sets.split(",")):
        sid = np.fromfile(os.path.join(a.data, f"{sname}.ids.i32"), dtype="int32")
        parts.append((torch.from_numpy(sid), np.memmap(os.path.join(a.data, f"{sname}.h.bf16"), dtype="uint16",
                                                     mode="r", shape=(sid.size, D))))
        seqs += [(len(parts) - 1, c * CHUNK, CHUNK, 0, CHUNK - 1, -1, f"{sname}:{c}") for c in range(sid.size // CHUNK)]
        say(f"set {sname}: {sid.size // CHUNK} chunks")
    if a.drop_public:
        dp = {f"{a.public_set}:{int(x)}" for x in open(a.drop_public).read().split()}
        n0 = len(seqs)
        seqs = [q for q in seqs if q[6] not in dp]
        say(f"--drop-public: {n0 - len(seqs)} public chunks removed")
    nraw = len(seqs)
    for gname in filter(None, a.gen.split(",")):
        sid = np.fromfile(os.path.join(a.data, f"{gname}.ids.i32"), dtype="int32")
        parts.append((torch.from_numpy(sid), np.memmap(os.path.join(a.data, f"{gname}.h.bf16"), dtype="uint16",
                                                     mode="r", shape=(sid.size, D))))
        n0 = len(seqs)
        for line in open(os.path.join(a.data, f"{gname}.meta.tsv")):
            f = line.split()
            if len(f) < 4 or not f[1].isdigit():
                continue
            off, pl, tl = int(f[1]), int(f[2]), int(f[3])
            lo = max(0, pl - 1 - a.gen_ctx)
            seqs.append((len(parts) - 1, off + lo, tl - lo, max(0, pl - 2 - lo), tl - lo - 1, pl - lo, f[0]))
        say(f"gen {gname}: {len(seqs) - n0} sequences, {sum(q[2] for q in seqs[n0:])} rows")

    g = torch.Generator().manual_seed(575)
    if len(seqs) > nraw:
        hold = [i for i in range(nraw, len(seqs)) if a.eval_all or a.gen_eval_only or seqs[i][6].startswith("x")
                or (a.gen_hold_mod and (i - nraw) % a.gen_hold_mod == 0)]
        hs = set(hold)
        leak = {f"{a.public_set}:{int(seqs[i][6].split('-p')[1])}" for i in hold if "-p" in seqs[i][6]}
        hs |= {i for i in range(nraw) if seqs[i][6] in leak}
        train = [i for i in torch.randperm(len(seqs), generator=g).tolist() if i not in hs]
        nho = len(hold)
    else:
        perm = torch.randperm(nraw, generator=g).tolist()
        if a.hold_ranges:
            rs = [tuple(int(x) for x in r.split(":")) for r in a.hold_ranges.split(",")]
            hold = [c for lo, hi in rs for c in range(lo, hi)]
            drop = {c for lo, hi in rs for c in range(lo - a.guard, hi + a.guard)}
            train = [c for c in perm if c not in drop]
            nho = len(hold)
        else:
            nho = max(8, int(nraw * a.holdout))
            hold, train = sorted(perm[:nho]), perm[nho:]

    dw = depth_weights(a.depths, a.dw)
    say(f"fq={a.fq} depths={a.depths} dw={dw} h_noise={a.h_noise} rollout_prob={a.rollout_prob} "
        f"top2_w={a.top2_weight} bias={a.train_router_bias} hot_exp={len(hot_exp)} "
        f"train={len(train)} hold={nho} params={sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M")

    def batch(chs):
        L_ = max(seqs[c][2] for c in chs)
        hb = torch.zeros(len(chs), L_, D, dtype=torch.int16)
        ib = torch.zeros(len(chs), L_, dtype=torch.long)
        vm = torch.zeros(len(chs), L_ - 1, dtype=torch.bool)
        gp = torch.zeros(len(chs), L_, dtype=torch.bool)
        for r, c in enumerate(chs):
            k, st, n, lo, hi, pl, _ = seqs[c]
            hb[r, :n] = torch.from_numpy(np.ascontiguousarray(parts[k][1][st:st + n]).copy().view("int16"))
            ib[r, :n] = parts[k][0][st:st + n].long()
            vm[r, max(0, lo):hi] = True
            if pl >= 0:
                gp[r, max(0, pl - 1):n - 1] = True
        ib = ib.to(dev)
        vm = vm.to(dev)
        if a.raw_amask:
            raw = torch.tensor([seqs[c][5] < 0 for c in chs], device=dev)[:, None]
            am = torch.zeros_like(vm)
            am[:, :-1] = assistant_mask(ib)[:, 2:]
            vm = vm & (am | ~raw)
        return hb.view(torch.bfloat16).to(dev, non_blocking=True), ib, vm, gp.to(dev)

    @torch.no_grad()
    def get_teacher(hb, ib, gp):
        nxt = torch.zeros_like(ib)
        nxt[:, :-1] = ib[:, 1:]
        if full_vocab:
            lab, tk_idx, tk_p = teacher_topk(hb, head_full, a.topk, a.tau)
            lab = torch.where(gp, nxt, lab)
            return lab, tk_idx, tk_p
        lab, pv, lv = teacher_vocab(hb, head_full, vocab_ids, vpos, a.tau)
        lab = torch.where(gp, nxt, lab)
        return lab, pv, vpos[lab]

    @torch.no_grad()
    def evaluate(tag):
        model.eval()
        acc = [0.0] * a.depths
        acc2 = [0.0] * a.depths
        n1 = 0
        tps = 0.0
        tps_t2 = 0.0
        for i in range(0, len(hold), a.batch):
            hb, ib, vm, gp = batch(hold[i:i + a.batch])
            lab = get_teacher(hb, ib, gp)[0]
            tok1, h1 = ib[:, 1:], hb[:, :-1]
            T = tok1.shape[1]
            if T <= a.depths:
                continue
            outs = model(tok1, h1, [None] * (a.depths - 1))
            alive = vm.clone()
            alive_t2 = vm.clone()
            exp = torch.ones_like(tok1, dtype=torch.float)
            exp_t2 = torch.ones_like(tok1, dtype=torch.float)
            for d, mh in enumerate(outs):
                top2_idx = torch.topk(model.draft_logits(mh), 2, dim=-1).indices
                p1 = top2_idx[..., 0] if full_vocab else vocab_ids[top2_idx[..., 0]]
                p2 = top2_idx[..., 1] if full_vocab else vocab_ids[top2_idx[..., 1]]
                tgt = torch.full_like(tok1, -1)
                tgt[:, :T - d] = lab[:, 1 + d:]
                if d:
                    ok = torch.zeros_like(alive)
                    ok[:, :T - d] = ib[:, 1 + d:1 + d + T - d] == lab[:, d:d + T - d]
                    alive = alive & ok
                    alive_t2 = alive_t2 & ok
                hit = alive & (p1 == tgt)
                # Simulated 2-branch tree: root/split allows either #1 or #2 draft to survive at depth d
                hit_t2 = alive_t2 & ((p1 == tgt) | ((p2 == tgt) & (d <= 1)))
                sl = slice(0, T - a.depths)
                acc[d] += hit[:, sl].float().sum().item()
                acc2[d] += hit_t2[:, sl].float().sum().item()
                alive = hit
                alive_t2 = hit_t2
                exp += hit.float()
                exp_t2 += hit_t2.float()
            v_ = vm[:, :T - a.depths]
            n1 += v_.sum().item()
            tps += exp[:, :T - a.depths][v_].sum().item()
            tps_t2 += exp_t2[:, :T - a.depths][v_].sum().item()
        model.train()
        n1 = max(1, n1)
        say(f"[eval {tag}] chain  " + " ".join(f"d{d+1}={acc[d]/n1:.4f}" for d in range(a.depths)) + f"  tok/pass={tps/n1:.3f}")
        say(f"[eval {tag}] tree2  " + " ".join(f"d{d+1}={acc2[d]/n1:.4f}" for d in range(a.depths)) + f"  tok/pass={tps_t2/n1:.3f}")
        return tps / n1, tps_t2 / n1

    base_c, base_t = evaluate("step0")
    if a.eval_only:
        return

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    steps = int(len(train) * a.epochs / a.batch)
    warmup = min(50, max(5, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / max(1, steps)))
    )
    best_score = base_t
    step = 0
    while step < steps:
        order = torch.randperm(len(train), generator=g).tolist()
        for i in range(0, len(order) - a.batch + 1, a.batch):
            if step >= steps:
                break
            hb, ib, vm, gp = batch([train[j] for j in order[i:i + a.batch]])
            with torch.no_grad():
                t_out = get_teacher(hb, ib, gp)
            lab = t_out[0]
            tok1, h1 = ib[:, 1:], hb[:, :-1]
            T = tok1.shape[1]
            if T <= a.depths:
                continue
            chain = []
            for d in range(1, a.depths):
                c = torch.zeros_like(tok1)
                c[:, :T - d] = lab[:, d:T]
                chain.append(c)
            outs = model(tok1, h1, chain, h_noise=a.h_noise, rollout_prob=a.rollout_prob)
            loss = 0.0
            mask = vm.clone()
            for d, mh in enumerate(outs):
                if d:
                    ok = torch.zeros_like(mask)
                    ok[:, :T - d] = ib[:, 1 + d:1 + T] == lab[:, d:T]
                    mask = mask & ok
                m = mask.clone()
                m[:, T - d:] = False
                if m.sum() == 0:
                    continue
                if full_vocab:
                    tk_idx_all, tk_p_all = t_out[1], t_out[2]
                    t_idx = torch.zeros((*tok1.shape, a.topk), dtype=torch.long, device=dev)
                    t_p = torch.zeros((*tok1.shape, a.topk), dtype=torch.float32, device=dev)
                    t_idx[:, :T - d] = tk_idx_all[:, 1 + d:]
                    t_p[:, :T - d] = tk_p_all[:, 1 + d:]
                    tl = torch.full_like(tok1, -1)
                    tl[:, :T - d] = lab[:, 1 + d:]
                    mh_m = mh[m]
                    idx_m = t_idx[m]
                    p_m = t_p[m]
                    tl_m = tl[m]
                    top2_w = a.top2_weight if (a.top2_weight > 0 and d <= 1) else 0.0
                    denom = m.sum().clamp(min=1)
                    term_sum = 0.0
                    for s0 in range(0, mh_m.shape[0], 256):
                        s1 = s0 + 256
                        term_sum = term_sum + torch.utils.checkpoint.checkpoint(
                            _full_vocab_loss_chunk,
                            mh_m[s0:s1], idx_m[s0:s1], p_m[s0:s1], tl_m[s0:s1],
                            model.head_v, a.tau, a.kl, a.ce, top2_w,
                            use_reentrant=False,
                        )
                    term = term_sum / denom
                else:
                    logits = model.draft_logits(mh).float()
                    lp = torch.log_softmax(logits / a.tau, dim=-1)
                    pv, lv = t_out[1], t_out[2]
                    tsoft = torch.zeros_like(lp)
                    tsoft[:, :T - d] = pv[:, 1 + d:]
                    tl = torch.full_like(tok1, -1)
                    tl[:, :T - d] = lv[:, 1 + d:]
                    soft = -(tsoft * lp).sum(-1)
                    hard = -lp.gather(-1, tl.clamp(min=0)[..., None]).squeeze(-1)
                    mh_ = m & (tl >= 0)
                    term = a.kl * (soft * m).sum() / m.sum().clamp(min=1) + a.ce * (hard * mh_).sum() / mh_.sum().clamp(min=1)
                    if a.top2_weight > 0 and d <= 1:
                        t2p, t2i = torch.topk(tsoft, 2, dim=-1)
                        r2_loss = -lp.gather(-1, t2i[..., 1:2]).squeeze(-1) * t2p[..., 1]
                        term = term + a.top2_weight * (r2_loss * m).sum() / m.sum().clamp(min=1)
                loss = loss + term * dw[d]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 10 == 0:
                say(f"step {step}/{steps} loss {float(loss):.4f} lr {sched.get_last_lr()[0]:.2e}")
            ck = a.ckpt_epochs and step % max(1, int(len(train) * a.ckpt_epochs / a.batch)) == 0
            if step % a.eval_every == 0 or step == steps or ck:
                cur_c, cur_t = evaluate(f"step{step}")
                if ck:
                    ep = step * a.batch / len(train)
                    save(model, os.path.join(a.out, f"ep{ep:.0f}"), step, cur_c, cur_t, base_t, include_bias=a.save_router_bias)
                if cur_t > best_score:
                    best_score = cur_t
                    save(model, a.out, step, cur_c, cur_t, base_t, include_bias=a.save_router_bias)
                    say(f"saved best tree2={cur_t:.3f} chain={cur_c:.3f} (base={base_t:.3f})")
    say(f"done best_tree2={best_score:.3f} base_tree2={base_t:.3f}")


if __name__ == "__main__":
    main()
