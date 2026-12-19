#!/usr/bin/env python3
"""IP-572: pack GSQ checkpoints into a copy of a NemoChonk Nano GGUF.

GSQ saves q-layerNN.safetensors with <hf name>.weight (bf16, = code * scale) and <hf name>.scale (one scale per
row and group of 32). The grids are signed and symmetric, so they map exactly onto llama.cpp types:
4-bit -> Q4_0, 5-bit -> Q5_0, 8-bit -> Q8_0 (one fp16 scale per 32 weights). 3-bit -> Q3_K: the codes (-4..3) are
kept exactly, and each scale is rounded onto Q3_K's grid (6-bit scale per 16 weights x fp16 scale per 256), so a
3-bit layer runs on stock llama.cpp kernels (rows must be a multiple of 256). Every other tensor is copied from the
base GGUF unchanged.

usage: pack_gguf.py <llama.cpp dir> <base.gguf> <ckpt dir> <bits> <out.gguf> <qkv_perm.npy> [--layers 0,1,...] [--exact-f16]
       [--q8-from nano.gguf [--q8-pattern REGEX]]   (latent projections and indexer q_b stay Q8_0 by default)
mixed layout (one width per group and block, from the RCO search):
       pack_gguf.py <llama.cpp dir> <base.gguf> - - <out.gguf> <qkv_perm.npy> --mix layout.json --root <dir>
       layout.json comes from scripts/ip573/layout_export.py: {group: {block, bits, tag, keys}}; the checkpoints of a
       tag are under <root>/<tag>/. 8-bit groups are taken from --q8-from. 2-bit has no exact llama.cpp type:
       --two-bit 3 packs such a group from its 3-bit source (larger, exact codes); the default is to stop.
qkv_perm.npy: GGUF row i of the GDP q|k|v stack = HF in_proj_qkv row perm[i] (map_check.py derives it).
"""
import argparse, glob, os, re, sys
import numpy as np, torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
for a in ("llama", "base", "ckpt", "bits", "out", "perm"):
    ap.add_argument(a)
ap.add_argument("--layers", default="")
ap.add_argument("--q8-from", default="", help="GGUF to take Q8_0 tensors from (e.g. nano.gguf)")
ap.add_argument("--q8-pattern", default=r"ffn_latent_(up|down)\.weight$|indexer\.attn_q_b\.weight$",
                help="tensors kept at Q8_0 from --q8-from: they are small, and every routed expert depends on the latents")
ap.add_argument("--f16", default="", metavar="REGEX",
                help="store F32 tensors matching REGEX as F16 (e.g. the MoE routers, 4.5 %% of decode reads at F32)")
ap.add_argument("--take", action="append", default=[], metavar="FILE=REGEX",
                help="copy tensors matching REGEX from FILE as they are (any type); repeatable, e.g. an output head arm")
ap.add_argument("--mix", default="", help="layout.json: one width per group and block (see the usage text)")
ap.add_argument("--root", default="", help="with --mix: the folder that holds one checkpoint folder per tag")
ap.add_argument("--two-bit", default="stop", choices=("stop", "3"),
                help="with --mix: what to do with a 2-bit group (no exact llama.cpp type)")
ap.add_argument("--exact-f16", action="store_true",
                help="write each GSQ tensor as F16 = code x its own scale (no llama.cpp grid): the reference that prices Q3_K's scale rounding")
ap.add_argument("--dry-run", action="store_true", help="read and check everything, print the summary, write nothing")
args = ap.parse_args()
sys.path.insert(0, os.path.join(args.llama, "gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

QTS = {3: gguf.GGMLQuantizationType.Q3_K, 4: gguf.GGMLQuantizationType.Q4_0, 5: gguf.GGMLQuantizationType.Q5_0, 8: gguf.GGMLQuantizationType.Q8_0}
if not args.mix:
    assert int(args.bits) in QTS, f"no exact llama.cpp type for {args.bits} bits"
PERM = torch.from_numpy(np.load(args.perm))
ONE = {"self_attn.in_proj_z": "attn_gate", "self_attn.out_proj": "attn_output", "mlp.up_proj": "ffn_up",
       "mlp.down_proj": "ffn_down", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
       "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "mlp.shared_experts.up_proj": "ffn_up_shexp",
       "mlp.shared_experts.down_proj": "ffn_down_shexp", "mlp.fc1_latent_proj": "ffn_latent_down",
       "mlp.fc2_latent_proj": "ffn_latent_up"}


def encode(codes, d16, BITS):
    """codes int [rows, cols] in LO..HI, d16 float16 [rows, cols/32] -> uint8 [rows, blocks*bytes] in ggml layout."""
    LO = -(1 << (BITS - 1))
    rows, cols = codes.shape
    nb = cols // 32
    c = codes.reshape(rows, nb, 32).numpy().astype(np.int16)
    d = d16.numpy().reshape(rows, nb, 1).view(np.uint8)  # fp16 little-endian, 2 bytes
    if BITS == 8:
        return np.concatenate([d, c.astype(np.int8).view(np.uint8)], -1).reshape(rows, -1)
    q = (c - LO).astype(np.uint8)  # 0..15 or 0..31
    lo = (q[..., :16] & 0xF) | ((q[..., 16:] & 0xF) << 4)
    if BITS == 4:
        return np.concatenate([d, lo], -1).reshape(rows, -1)
    hb = ((q >> 4) & 1).astype(np.uint32)  # Q5_0: bit i of qh = high bit of element i
    qh = (hb << np.arange(32, dtype=np.uint32)).sum(-1, dtype=np.uint32).reshape(rows, nb, 1).view(np.uint8)
    return np.concatenate([d, qh, lo], -1).reshape(rows, -1)


def encode_q3k(codes, s):
    """codes int [rows, cols] in -4..3, s float [rows, cols/32] -> (uint8 [rows, sb*110] in ggml block_q3_K layout,
    float32 [rows, cols] of the values ggml decodes). Each 16-weight scale = d * l, l in -32..31, d fp16 per 256."""
    rows, cols = codes.shape
    assert cols % 256 == 0, f"Q3_K needs rows of a multiple of 256, got {cols}"
    nsb = cols // 256
    g = cols // s.shape[1]                                           # GSQ group: 32 (repeat) or 16 (Q3_K native)
    assert g in (16, 32), g
    s16 = s.float().repeat_interleave(g // 16, dim=1).numpy().reshape(rows, nsb, 16)
    # GSQ scales are signed. ggml's convention: the scale of largest magnitude maps to l = -32, the rest to -32..31
    ext = np.take_along_axis(s16, np.abs(s16).argmax(-1)[..., None], -1)[..., 0]
    d = (-ext / 32).astype(np.float16)
    assert (d != 0).all(), "a 256-weight block has all-zero scales"
    r = s16 / d.astype(np.float32)[..., None]
    l = np.clip(np.rint(r), -32, 31)
    l = np.where(l == 0, np.where(r < 0, -1, 1), l).astype(np.int16)   # never zero a 16-weight group
    sc = (l + 32).astype(np.uint8)                                   # 0..63, 6-bit field
    scales = np.zeros((rows, nsb, 12), np.uint8)
    for j in range(16):
        if j < 8:
            scales[..., j] |= sc[..., j] & 0xF
        else:
            scales[..., j - 8] |= (sc[..., j] & 0xF) << 4
        scales[..., j % 4 + 8] |= (sc[..., j] >> 4) << (2 * (j // 4))
    q = (codes.numpy().astype(np.int16) + 4).astype(np.uint8).reshape(rows, nsb, 2, 4, 32)   # [half, j, k]
    sh = np.arange(4, dtype=np.uint8).reshape(1, 1, 1, 4, 1) * 2
    qs = ((q & 3) << sh).sum(3, dtype=np.uint8).reshape(rows, nsb, 64)
    hb = np.arange(8, dtype=np.uint8).reshape(1, 1, 2, 4, 1)
    hm = ((q >> 2) << hb).sum((2, 3), dtype=np.uint8).reshape(rows, nsb, 32)
    raw = np.concatenate([hm, qs, scales, d.reshape(rows, nsb, 1).view(np.uint8)], -1).reshape(rows, -1)
    dl = d.astype(np.float32)[..., None] * l.astype(np.float32)      # [rows, nsb, 16]
    ref = codes.numpy().astype(np.float32).reshape(rows, nsb, 16, 16) * dl[..., None]
    return raw, ref.reshape(rows, cols)


def to_codes(w, s, BITS):
    LO, HI = -(1 << (BITS - 1)), (1 << (BITS - 1)) - 1
    w, s = w.float(), s.float()
    assert BITS == 3 or w.shape[1] // s.shape[1] == 32, f"{BITS}-bit needs groups of 32, got {w.shape[1] // s.shape[1]}"
    q = w / s.repeat_interleave(w.shape[1] // s.shape[1], dim=1)
    c = q.round()
    off = float((q - c).abs().max())
    if off > 0.1 or c.min() < LO or c.max() > HI:
        raise SystemExit(f"weights are not on the {BITS}-bit grid: max off {off}, range {c.min()}..{c.max()}")
    if BITS == 3:
        return c.to(torch.int16), s, 0
    d16 = s.to(torch.float16)
    inexact = int((d16.float() != s).sum())
    return c.to(torch.int16), d16, inexact


reader = gguf.GGUFReader(args.base)
q8r = {t.name: t for t in gguf.GGUFReader(args.q8_from).tensors} if args.q8_from else {}
Q8RE = re.compile(args.q8_pattern)
TAKE = []
for spec in args.take:
    f, rx = spec.split("=", 1)
    TAKE.append(({t.name: t for t in gguf.GGUFReader(f).tensors}, re.compile(rx), f))
shape = {t.name: (int(t.shape[1]), int(t.shape[0])) for t in reader.tensors if len(t.shape) >= 2}  # (rows, cols)
want = {int(x) for x in args.layers.split(",") if x}
new, stats = {}, {"tensors": 0, "inexact_scales": 0}
q8_take, widths = set(), {}


def names_of(li, sub):
    if sub == "self_attn.in_proj_qkv":
        return [f"blk.{li}.{g}.weight" for g in ("attn_q", "attn_k", "attn_v")]
    return [f"blk.{li}.{ONE[sub]}.weight"]


jobs = {}   # checkpoint file -> (block, {hf sub-key: bits}); None = every tensor in the file at args.bits
if args.mix:
    import json
    assert args.root and not want, "--mix needs --root and takes no --layers"
    for group, row in sorted(json.load(open(args.mix)).items()):
        li, bits, tag = int(row["block"]), int(row["bits"]), row["tag"]
        if bits == 2:
            if args.two_bit == "stop":
                raise SystemExit(f"{group} is 2-bit: no exact llama.cpp type. Use --two-bit 3, or keep it out of this layout.")
            bits, tag = 3, row["tag3"]
            stats["two_bit_as_3"] = stats.get("two_bit_as_3", 0) + 1
        for sub in row["keys"]:
            for name in names_of(li, sub):
                assert name in shape, (group, name)
                widths[name] = bits
            if bits == 8:
                q8_take.update(names_of(li, sub))
                continue
            hit = glob.glob(os.path.join(args.root, tag, "**", f"q-layer{li:02d}.safetensors"), recursive=True)
            assert len(hit) == 1, (group, tag, hit)
            jobs.setdefault(hit[0], (li, {}))[1][sub] = bits
    assert not q8_take or args.q8_from, "the layout has 8-bit groups: give --q8-from"
else:
    for f in sorted(glob.glob(os.path.join(args.ckpt, "**", "q-layer*.safetensors"), recursive=True)):
        li = int(re.search(r"q-layer(\d+)", f).group(1))
        if not want or li in want:
            jobs[f] = (li, None)
for f, (li, subs) in sorted(jobs.items(), key=lambda x: (x[1][0], x[0])):
    st = load_file(f)
    have = sorted({k.rsplit(".", 1)[0] for k in st})
    done = 0
    for n in have:
        sub = n.split(f"layers.{li}.", 1)[1]
        if subs is not None and sub not in subs:
            continue
        bits = int(args.bits) if subs is None else subs[sub]
        codes, d16, inexact = to_codes(st[n + ".weight"], st[n + ".scale"], bits)
        stats["inexact_scales"] += inexact
        done += 1
        if sub == "self_attn.in_proj_qkv":
            codes, d16 = codes[PERM], d16[PERM]
            r0 = 0
            for name in names_of(li, sub):
                r = shape[name][0]
                new[name] = (codes[r0:r0 + r], d16[r0:r0 + r], bits)
                r0 += r
            assert r0 == codes.shape[0]
        else:
            name = names_of(li, sub)[0]
            assert tuple(codes.shape) == shape[name], (name, codes.shape, shape[name])
            new[name] = (codes, d16, bits)
    if subs is not None:
        missing = set(subs) - {n.split(f"layers.{li}.", 1)[1] for n in have}
        assert not missing, (f, missing)
    print(f"layer {li}: {done} GSQ tensors from {f}", flush=True)
if args.mix:
    from collections import Counter
    c = Counter(widths.values())
    print("layout: " + ", ".join(f"{c[b]} tensors at {b} bits" for b in sorted(c)), flush=True)
    assert set(new) | q8_take == set(widths), sorted(set(widths) - set(new) - q8_take)[:5]
if args.dry_run:
    print("dry run: nothing written"); sys.exit(0)

writer = gguf.GGUFWriter(args.out, arch=reader.get_field(gguf.Keys.General.ARCHITECTURE).contents(),
                         endianess=reader.endianess)
for field in reader.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    sub = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    writer.add_key_value(field.name, field.contents(), vt, sub_type=sub)
packed = {}
stats["q8_kept"] = 0
for t in reader.tensors:
    took = next(((m[t.name], f) for m, rx, f in TAKE if rx.search(t.name)), None)
    if took:
        src = took[0]
        packed[t.name] = src.data
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
        print(f"took {t.name} ({src.tensor_type.name}) from {took[1]}")
    elif args.f16 and re.search(args.f16, t.name) and t.tensor_type == gguf.GGMLQuantizationType.F32:
        raw = np.asarray(t.data, dtype=np.float32).astype(np.float16)
        assert np.isfinite(raw).all(), t.name
        packed[t.name] = raw
        writer.add_tensor_info(t.name, raw.shape, raw.dtype, raw.nbytes, gguf.GGMLQuantizationType.F16)
        stats["f16"] = stats.get("f16", 0) + 1
    elif q8r and (t.name in q8_take or (Q8RE.search(t.name) and not (args.mix and t.name in new))):  # a layout decides its own tensors
        src = q8r[t.name]
        assert src.tensor_type == gguf.GGMLQuantizationType.Q8_0, (t.name, src.tensor_type)
        packed[t.name] = src.data
        writer.add_tensor_info(t.name, src.data.shape, src.data.dtype, src.data.nbytes, src.tensor_type)
        stats["q8_kept"] += 1
    elif t.name in new and args.exact_f16:
        codes, d16, BITS = new[t.name]
        raw = (codes.float() * d16.float().repeat_interleave(codes.shape[1] // d16.shape[1], dim=1)).numpy().astype(np.float16)
        assert np.isfinite(raw).all(), t.name
        packed[t.name] = raw
        writer.add_tensor_info(t.name, raw.shape, raw.dtype, raw.nbytes, gguf.GGMLQuantizationType.F16)
        stats["tensors"] += 1
    elif t.name in new:
        codes, d16, BITS = new[t.name]
        QT = QTS[BITS]
        if BITS == 3:
            raw, ref = encode_q3k(codes, d16)
            back = dequantize(raw, QT).reshape(codes.shape)  # round trip through ggml's own decoder
            assert np.allclose(back.astype(np.float32), ref, rtol=1e-6, atol=0), t.name
            w = (codes.float() * d16.float().repeat_interleave(codes.shape[1] // d16.shape[1], dim=1)).numpy()
            stats["q3k_scale_err"] = max(stats.get("q3k_scale_err", 0.0),
                                         float(np.abs(ref - w).sum() / max(np.abs(w).sum(), 1e-30)))
        else:
            raw = encode(codes, d16, BITS)
            back = dequantize(raw, QT).reshape(codes.shape)  # round trip through ggml's own decoder
            ref = (codes.float() * d16.float().repeat_interleave(32, dim=1)).numpy()
            assert np.array_equal(back.astype(np.float32), ref.astype(np.float32)), t.name
        packed[t.name] = raw
        writer.add_tensor_info(t.name, raw.shape, raw.dtype, raw.nbytes, QT)
        stats["tensors"] += 1
    else:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for t in reader.tensors:
    writer.write_tensor_data(packed[t.name] if t.name in packed else t.data, tensor_endianess=reader.endianess)
writer.close()
print(f"stored {stats.get('f16', 0)} F32 tensors as F16")
print(f"kept {stats['q8_kept']} tensors at Q8_0 from {args.q8_from or '-'}")
if "q3k_scale_err" in stats:
    print(f"Q3_K scale rounding: worst tensor moves {stats['q3k_scale_err']:.4%} of its absolute weight mass")
if stats.get("two_bit_as_3"):
    print(f"{stats['two_bit_as_3']} 2-bit groups packed from their 3-bit source")
kind = "F16 (exact GSQ scales)" if args.exact_f16 else "a mixed layout" if args.mix else QTS[int(args.bits)].name
print(f"packed {stats['tensors']} tensors as {kind} into {args.out}; scales not exact in fp16: {stats['inexact_scales']}")
