"""IP-572: GSQ model wrapper for NemoChonk Nano (Mistral5Nemochonk, transformers PR #52217).

Quantizes the dense trunk only: attention / GDP projections, dense MLPs, shared experts and the MoE latent
projections. The routed experts stay as published (MXFP4); the indexer and the GDP a/b projections stay
unquantized, as in the IP-571 GGUF. Install as GSQ/src/models/nemochonk.py (see gsq.patch).

Model facts this wrapper handles:
- The residual stream is 3 hyper-connection streams [B, T, 3, H]. GSQ's buffers are [N, T, hidden]; the wrapper
  stores activations flat as [N, T, 3*H] and each decoder layer's forward accepts and returns the flat form.
- Checkpoint dense linears are MXFP8 and experts MXFP4; they are expanded to bf16 on load with transformers'
  own Fp8Dequantize op (exact: every MXFP8/MXFP4 value is representable in bf16).
- Masks differ by layer type (indexed vs linear attention); they are built once with the model's own helpers.
- 7 layers have no MLP; the MLP stage is skipped for them.
- Results are written per layer to <checkpoint_dir>/q-layerNN.safetensors as `<name>.weight` (quantized, bf16)
  and `<name>.scale` ([out, in/groupsize]); resume reloads them.
"""
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
from safetensors.torch import load_file as safe_load_file
from safetensors.torch import save_file as safe_save_file

from .base import BaseModelWrapper

EXCLUDE = re.compile(r"\.indexer\.|\.in_proj_a$|\.in_proj_b$")
# IP572_GSQ_EXCLUDE: extra regex of linears kept at full precision (served at Q8_0), e.g. the MoE groups the
# Halo3 sims show cost most at 4 bits; later layers then calibrate against the inputs they get when served.
if os.environ.get("IP572_GSQ_EXCLUDE"):
    EXCLUDE = re.compile(EXCLUDE.pattern + "|" + os.environ["IP572_GSQ_EXCLUDE"])


# IP572_GSQ_HOT_EXPERTS: routed experts made quantisable, "39:3,17,...;52:..." (checkpoint layer: expert ids).
# Each listed expert becomes two nn.Linear (w1 = up [4096, 768], w2 = down [768, 4096]) that see only the tokens
# routed to it, so GPTQ's Hessian and GSQ's training are per expert. Unlisted experts keep the native values.
# To price the experts alone, pair it with IP572_GSQ_EXCLUDE='^(?!.*\.experts\.hot\.)' and start_layer = the layer.
HOT = {int(k): [int(e) for e in v.split(",") if e] for k, v in
       (x.split(":") for x in os.environ.get("IP572_GSQ_HOT_EXPERTS", "").split(";") if x)}
HOT_NAME = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.hot\.(\d+)\.(w[12])$")


class HotExperts(nn.Module):
    """Mistral5NemochonkTextExperts with some experts split out as nn.Linear modules (same routing math)."""

    def __init__(self, base, hot):
        super().__init__()
        self.num_experts, self.act_fn = base.num_experts, base.act_fn
        self.up_proj, self.down_proj = base.up_proj, base.down_proj      # checkpoint names stay valid
        e_out, e_in = base.up_proj.shape[1:]
        self.hot = nn.ModuleDict({str(e): nn.ModuleDict({
            "w1": nn.Linear(e_in, e_out, bias=False, device="meta", dtype=torch.bfloat16),
            "w2": nn.Linear(e_out, e_in, bias=False, device="meta", dtype=torch.bfloat16)}) for e in hot})

    def materialise(self, device):
        """Copy the listed experts' native values into their linears (after the layer's weights are loaded)."""
        for e, m in self.hot.items():
            for which, src in (("w1", self.up_proj), ("w2", self.down_proj)):
                set_module_tensor_to_device(m, f"{which}.weight", device, value=src[int(e)].detach().clone(), dtype=src.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit[:, 0].tolist():
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            x = hidden_states[tok]
            if str(e) in self.hot:
                m = self.hot[str(e)]
                y = m["w2"](self.act_fn(m["w1"](x)))
            else:
                with torch.no_grad():
                    y = F.linear(self.act_fn(F.linear(x, self.up_proj[e])), self.down_proj[e])
            out.index_add_(0, tok, (y * top_k_weights[tok, pos, None]).to(out.dtype))
        return out


class FrozenLinear(nn.Module):
    """Excluded linears: same parameters and math as nn.Linear, but not an nn.Linear, so GSQ never selects them."""

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class NemoChonkWrapper(BaseModelWrapper):
    def __init__(self, model_name, tokenizer, batch_size, seqlen, device, dtype):
        super().__init__(model_name, tokenizer, batch_size, seqlen, device, dtype)
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize

        self._deq = Fp8Dequantize(None)
        cfg = self.model.config
        self.layer_prefix = "model.language_model.layers"
        self.num_layers = cfg.num_hidden_layers
        self.layer_types = list(cfg.layer_types)
        self.hc = cfg.hc_mult
        self.hidden = cfg.hidden_size
        self.act_hidden = self.hc * self.hidden  # GSQ buffer width (flat streams)
        self.is_moe = False
        self.inplace_all = True  # trainer patch: write hard weights in place for every stage
        self._masks = None
        self._pos = None
        self._qstore = {}  # name -> (weight, scale) of the layer in progress

        for idx, experts in HOT.items():
            mlp = self.model.model.layers[idx].mlp
            mlp.experts = HotExperts(mlp.experts, experts)
        for name, mod in self.model.named_modules():
            if isinstance(mod, nn.Linear) and EXCLUDE.search(name):
                mod.__class__ = FrozenLinear
        for layer in self.model.model.layers:
            self._flatten_io(layer)

    # ---- shapes -------------------------------------------------------------------------------------------
    def _flatten_io(self, layer):
        orig = layer.forward
        hc, h = self.hc, self.hidden

        def forward(hidden_states, *args, **kwargs):
            flat = hidden_states.dim() == 3
            if flat:
                hidden_states = hidden_states.view(*hidden_states.shape[:2], hc, h)
            out = orig(hidden_states, *args, **kwargs)
            if isinstance(out, tuple):
                out = out[0]
            return out.flatten(2) if flat else out

        layer.forward = forward

    # ---- loading: expand MXFP8 / MXFP4 to bf16 ------------------------------------------------------------
    def _read(self, name):
        shard = os.path.join(self.ckpt_path, self._name_to_shard[name])
        with safe_open(shard, framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def _set_tensors(self, name_shard_pairs):
        for ckpt_name, _ in name_shard_pairs:
            if ckpt_name.endswith("_scale_inv") or ckpt_name.endswith("inv_freq"):
                continue
            t = self._read(ckpt_name)
            scale_name = ckpt_name + "_scale_inv"
            if scale_name in self._name_to_shard:
                q = t.to(self.device)
                s = self._read(scale_name).to(self.device)
                if s.dtype != torch.uint8 and not s.dtype.is_floating_point:
                    s = s.view(torch.uint8)
                if s.dtype.itemsize == 1 and s.dtype != torch.uint8:  # float8_e8m0fnu
                    s = s.view(torch.uint8)
                if q.dim() == 3:  # routed experts [E, out, in/2]: expand 32 experts at a time to bound memory
                    t = torch.empty(*q.shape[:-1], s.shape[-1] * 32, dtype=torch.bfloat16, device=self.device)
                    for i in range(0, q.shape[0], 32):
                        t[i:i + 32] = self._deq._dequantize_one(q[i:i + 32], s[i:i + 32], torch.bfloat16)
                else:
                    t = self._deq._dequantize_one(q, s, torch.bfloat16)
                del q, s
            model_name = ckpt_name.replace(".language_model", "")
            set_module_tensor_to_device(self.model, model_name, self.device, value=t.to(self.device), dtype=t.dtype)

    def move_layer_to_gpu(self, layer_name):
        super().move_layer_to_gpu(layer_name)
        idx = int(layer_name.split(".")[-1])
        if idx in HOT:
            self.model.model.layers[idx].mlp.experts.materialise(self.device)

    def _offload_names_to_meta(self, name_shard_pairs):
        names = [p if isinstance(p, str) else p[0] for p in name_shard_pairs]
        super()._offload_names_to_meta([n for n in names if not n.endswith("_scale_inv")])

    # ---- layout --------------------------------------------------------------------------------------------
    def _layer_prefixes(self, layer_name):
        base = f"{self.layer_prefix}.{int(layer_name.split('.')[-1])}"
        non_mlp = [f"{base}.{p}" for p in ("attn_hc", "input_layernorm", "self_attn", "ffn_hc", "post_attention_layernorm")]
        return {"non_mlp": non_mlp, "mlp": [f"{base}.mlp"]}

    def get_layer_module(self, idx):
        return self.model.model.layers[idx]

    def move_embed_to(self, device):
        names = self._names_from_ckpt(["model.language_model.embed_tokens"])
        if device == "meta":
            self._offload_names_to_meta(names)
        else:
            self._set_tensors(names)

    def move_output_heads_to(self, device):
        names = self._names_from_ckpt(["model.language_model.norm", "model.language_model.hc_head", "lm_head"])
        if device == "meta":
            self._offload_names_to_meta(names)
        else:
            self._set_tensors(names)

    # ---- inputs and masks ----------------------------------------------------------------------------------
    def _build_masks(self, seqlen):
        from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

        emb = torch.zeros(1, seqlen, self.hidden, dtype=self.dtype, device=self.device)
        pos = torch.arange(seqlen, device=self.device).unsqueeze(0)
        kw = {"config": self.model.config, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": pos}
        self._masks = {
            "indexed_attention": create_compression_mask(**kw),
            "linear_attention": create_recurrent_attention_mask(**kw),
        }
        self._pos = pos

    def get_inputs(self, data_dict, data_loader):
        layer0 = self.get_layer_module(0)
        state = {"i": 0}

        def hook(_, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            start = state["i"] * self.batch_size
            end = min(start + x.shape[0], data_dict["input"].shape[0])
            data_dict["input"][start:end] = x.flatten(2)[: end - start].detach().cpu()
            state["i"] += 1
            raise ValueError

        handle = layer0.register_forward_pre_hook(hook, with_kwargs=True)
        for batch in data_loader:
            try:
                self.model(batch.to(self.device))
            except ValueError:
                pass
        handle.remove()
        if self._masks is None:
            self._build_masks(data_dict["input"].shape[1])

    @staticmethod
    def _expand(m, b):
        if isinstance(m, torch.Tensor) and m.dim() >= 1 and m.shape[0] == 1 and b > 1:
            return m.expand(b, *m.shape[1:])
        return m

    def _build_layer_inputs(self, batch_size):
        lt = self.layer_types[self.current_layer_idx]
        return {
            "attention_mask": self._expand(self._masks[lt], batch_size),
            "position_ids": self._pos,
            "use_cache": False,
        }

    # ---- the attention half of a decoder layer (GSQ's attention stage target) -------------------------------
    def get_mlp_input(self, batch):
        layer = self.get_layer_module(self.current_layer_idx)
        kw = self._build_layer_inputs(batch.shape[0])
        x = batch.view(*batch.shape[:2], self.hc, self.hidden)
        dtype = x.dtype
        post, comb, h = layer.attn_hc(x)
        h = layer.input_layernorm(h.to(dtype=layer.input_layernorm.weight.dtype))
        if layer.layer_type == "linear_attention":
            h = layer.self_attn(hidden_states=h, cache=None, attention_mask=kw["attention_mask"])
        else:
            h, _ = layer.self_attn(hidden_states=h, attention_mask=kw["attention_mask"],
                                   position_ids=kw["position_ids"], cache=None, use_cache=False)
        out = torch.addcmul(x * comb.unsqueeze(-1), h.to(dtype).unsqueeze(-2), post.unsqueeze(-1))
        return out.flatten(2)

    def get_mlp_output(self, mlp_input_batch):
        raise NotImplementedError("NemoChonk runs the dense GSQ path (is_moe=False)")

    def get_layer_initialization(self, trainer, gpt_all, config, logging, is_attn=False):
        if not is_attn and self.get_layer_module(self.current_layer_idx).mlp is None:
            return
        return super().get_layer_initialization(trainer, gpt_all, config, logging, is_attn=is_attn)

    # ---- results: in place during the layer, one file per layer ------------------------------------------------
    def update_quantized_weights(self, layer_name, quantized_weights):
        super().update_quantized_weights(layer_name, quantized_weights)
        scale = quantized_weights[1][0] if isinstance(quantized_weights[1], tuple) else quantized_weights[1]
        self._qstore[layer_name] = (quantized_weights[0].detach().to("cpu", torch.bfloat16).contiguous(),
                                    scale.detach().to("cpu", torch.float32).contiguous())

    def save_attention_to_disc(self, pfx):
        pass

    def save_prefixes_to_disc(self, prefixes, exclude=[]):
        pass

    def _qfile(self, idx):
        return os.path.join(self.save_dir, f"q-layer{idx:02d}.safetensors")

    def load_from_disc(self, layer_name):
        idx = int(layer_name.split(".")[-1])
        mine = {k: v for k, v in self._qstore.items() if k.startswith(f"{self.layer_prefix}.{idx}.")}
        if mine:
            # Layer just trained: its weights are live and quantized. Write them once (rank 0).
            if self.rank == 0:
                os.makedirs(self.save_dir, exist_ok=True)
                out = {}
                for k, (w, s) in mine.items():
                    h = HOT_NAME.match(k)
                    if h:   # pack_gguf-style name of the native expert tensor: layers.N.experts.E.w1/w2
                        k = f"layers.{h[1]}.experts.{h[2]}.{h[3]}"
                    out[f"{k}.weight"], out[f"{k}.scale"] = w, s
                safe_save_file(out, self._qfile(idx) + ".tmp")
                os.replace(self._qfile(idx) + ".tmp", self._qfile(idx))
            for k in mine:
                del self._qstore[k]
            return
        # Resume: load the published weights, then put the saved quantized weights in place.
        self.move_layer_to_gpu(layer_name)
        path = self._qfile(idx)
        if not os.path.exists(path):
            return
        for k, t in safe_load_file(path, device="cpu").items():
            h = re.match(r"^layers\.(\d+)\.experts\.(\d+)\.(w[12])\.weight$", k)
            if h:
                self.model.model.layers[int(h[1])].mlp.experts.materialise(self.device)
                k = f"model.language_model.layers.{h[1]}.mlp.experts.hot.{h[2]}.{h[3]}.weight"
            if k.endswith(".weight"):
                set_module_tensor_to_device(self.model, k.replace(".language_model", ""), self.device,
                                            value=t.to(self.device), dtype=t.dtype)

    @torch.no_grad()
    def ppl_evaluation(self, read_from_disk=-1):
        return float("nan")  # measured in llama.cpp after packing (KLD vs Q8_0), not here
