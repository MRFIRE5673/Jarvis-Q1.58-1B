"""Export a Jarvis native FP32 checkpoint to packed 2-bit ternary + FP8 E4M3 embedding/LM-head format.

Format (magic = b"JT2B", version = 1):
  - Header: 4B magic + 4B uint32 version + 4B uint32 json_len + UTF-8 JSON manifest
  - Ternary projections (qkv, out, w1, w2 for layers 0..23):
      2-bit codes packed 4/byte: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10
      FP32 alpha scale per tensor stored in manifest
  - Tied tok_emb / lm_head [Vpad, C]: FP8 E4M3 (uint8) + FP32 scale = amax / 448.0
  - Small non-ternary tensors (final_norm, norm1, norm2, gamma_raw, router, lsf_vscale, expert_biases): FP32
"""
import argparse
import json
import os
import struct
import numpy as np
import torch

L = 24
C = 1024
H = 16
HI = 2048
VP = 50304


def _read_f32(f, count):
    a = np.fromfile(f, dtype="<f4", count=count)
    if a.size != count:
        raise ValueError(f"Truncated read: {a.size}/{count}")
    return a


def pack_ternary_2bit(w_fp32: np.ndarray):
    alpha = float(np.mean(np.abs(w_fp32)))
    a_inv = 1.0 / (alpha + 1e-8)
    wt = np.clip(np.rint(w_fp32 * np.float32(a_inv)), -1.0, 1.0).astype(np.int8)
    # code: 0->0, +1->1, -1->2
    codes = np.zeros(wt.size, dtype=np.uint8)
    codes[wt == 1] = 1
    codes[wt == -1] = 2
    assert codes.size % 4 == 0
    c4 = codes.reshape(-1, 4)
    packed = c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
    return packed.astype(np.uint8), alpha


def unpack_ternary_2bit(packed: np.ndarray, alpha: float, shape):
    lut = np.array([0.0, alpha, -alpha, 0.0], dtype=np.float32)
    c0 = packed & 0x3
    c1 = (packed >> 2) & 0x3
    c2 = (packed >> 4) & 0x3
    c3 = (packed >> 6) & 0x3
    codes = np.empty((packed.size, 4), dtype=np.uint8)
    codes[:, 0] = c0; codes[:, 1] = c1; codes[:, 2] = c2; codes[:, 3] = c3
    return lut[codes.reshape(-1)].reshape(shape)


def quant_fp8_e4m3(x_fp32: np.ndarray):
    t = torch.from_numpy(x_fp32.copy())
    amax = float(t.abs().max().item())
    scale = max(amax, 1e-12) / 448.0
    q = (t / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).numpy(), scale


def dequant_fp8_e4m3(q_u8: np.ndarray, scale: float, shape):
    t = torch.from_numpy(q_u8.copy()).view(torch.float8_e4m3fn)
    return (t.to(torch.float32) * scale).numpy().reshape(shape)


def _resolve_dims(ckpt_path: str, n_layers=None, d_model=None, n_heads=None, expert_hidden=None, n_experts=None):
    meta_path = ckpt_path + ".meta.json"
    cfg = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                cfg = json.load(f).get("config", {})
        except Exception:
            cfg = {}
    lv = int(n_layers if n_layers is not None else cfg.get("n_layers", L))
    cv = int(d_model if d_model is not None else cfg.get("d_model", C))
    hv = int(n_heads if n_heads is not None else cfg.get("n_heads", cv // 64))
    hiv = int(expert_hidden if expert_hidden is not None else cfg.get("expert_hidden", cv * 2))
    ev = int(n_experts if n_experts is not None else cfg.get("n_experts", 4))
    return lv, cv, hv, hiv, ev


def read_ckpt_weights(ckpt_path: str, n_experts: int, n_layers: int = L, d_model: int = C, n_heads: int = H, expert_hidden: int = HI):
    fsize = os.path.getsize(ckpt_path)
    core_floats = VP * d_model + d_model + n_layers * (3 * d_model * d_model + d_model * d_model + n_experts * expert_hidden * d_model + n_experts * d_model * expert_hidden + 2 * d_model + n_heads)
    core_bytes = 4 + core_floats * 4
    router_floats = n_layers * n_experts * d_model
    routed_bytes = core_bytes + router_floats * 4
    adam_floats = VP * d_model + d_model + n_layers * (3 * d_model * d_model + d_model * d_model + n_experts * expert_hidden * d_model + n_experts * d_model * expert_hidden + n_experts * d_model)
    full_bytes = routed_bytes + 2 * adam_floats * 4
    full_bytes_legacy = full_bytes + router_floats * 4
    v2_extra_bytes = (n_layers + n_layers * n_experts) * 4
    if fsize < routed_bytes:
        raise ValueError(f"Checkpoint too small ({fsize} B) for L={n_layers} C={d_model} E={n_experts} hi={expert_hidden}")
    has_v2 = (fsize == full_bytes + v2_extra_bytes) or (fsize == full_bytes_legacy + v2_extra_bytes)
    w = {}
    with open(ckpt_path, "rb") as f:
        step = struct.unpack("<i", f.read(4))[0]
        w["step"] = step
        w["emb"] = _read_f32(f, VP * d_model).reshape(VP, d_model)
        w["final_norm"] = _read_f32(f, d_model)
        for l in range(n_layers):
            w[f"qkv.{l}"] = _read_f32(f, 3 * d_model * d_model)
            w[f"out.{l}"] = _read_f32(f, d_model * d_model)
            w[f"w1.{l}"] = _read_f32(f, n_experts * expert_hidden * d_model)
            w[f"w2.{l}"] = _read_f32(f, n_experts * d_model * expert_hidden)
            w[f"norm1.{l}"] = _read_f32(f, d_model)
            w[f"norm2.{l}"] = _read_f32(f, d_model)
            w[f"gamma.{l}"] = _read_f32(f, n_heads)
        for l in range(n_layers):
            w[f"router.{l}"] = _read_f32(f, n_experts * d_model)
        if has_v2:
            f.seek(fsize - v2_extra_bytes)
            for l in range(n_layers):
                w[f"lsf_vscale.{l}"] = _read_f32(f, 1)
            w["expert_biases"] = _read_f32(f, n_layers * n_experts).reshape(n_layers, n_experts)
        else:
            for l in range(n_layers):
                w[f"lsf_vscale.{l}"] = np.ones(1, dtype="<f4")
            w["expert_biases"] = np.zeros((n_layers, n_experts), dtype="<f4")
    w["_has_v2"] = has_v2
    return w


def export_2bit(ckpt_path: str, out_path: str, n_experts: int = None, n_layers: int = None, d_model: int = None, n_heads: int = None, expert_hidden: int = None):
    lv, cv, hv, hiv, ev = _resolve_dims(ckpt_path, n_layers, d_model, n_heads, expert_hidden, n_experts)
    w = read_ckpt_weights(ckpt_path, ev, lv, cv, hv, hiv)
    has_v2 = bool(w.pop("_has_v2", False))
    blobs = []
    manifest = {"format": "jarvis_ternary_2bit_fp8_emb", "step": w["step"], "L": lv, "C": cv, "H": hv, "E": ev, "hi": hiv, "Vp": VP, "has_v2_scalars": has_v2, "tensors": {}}
    offset = 0

    def add_blob(name, arr_bytes, meta):
        nonlocal offset
        meta["offset"] = offset
        meta["nbytes"] = len(arr_bytes)
        manifest["tensors"][name] = meta
        blobs.append(arr_bytes)
        offset += len(arr_bytes)

    emb_q, emb_scale = quant_fp8_e4m3(w["emb"])
    add_blob("emb", emb_q.tobytes(), {"dtype": "fp8_e4m3", "shape": [VP, cv], "scale": emb_scale})

    small_keys = (
        ["final_norm"]
        + [f"{p}.{l}" for l in range(lv) for p in ("norm1", "norm2", "gamma", "router", "lsf_vscale")]
        + ["expert_biases"]
    )
    for key in small_keys:
        arr = w[key].astype("<f4")
        add_blob(key, arr.tobytes(), {"dtype": "fp32", "shape": list(arr.shape)})

    for l in range(lv):
        for p in ("qkv", "out", "w1", "w2"):
            k = f"{p}.{l}"
            pk, alpha = pack_ternary_2bit(w[k])
            add_blob(k, pk.tobytes(), {"dtype": "ternary_2bit", "shape": [int(w[k].size)], "alpha": alpha})

    jbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"JT2B")
        f.write(struct.pack("<II", 1, len(jbytes)))
        f.write(jbytes)
        for b in blobs:
            f.write(b)

    sz = os.path.getsize(out_path)
    print(f"[export_2bit] L={lv} C={cv} H={hv} hi={hiv} E={ev} step={w['step']} v2_scalars={has_v2} -> {out_path} ({sz / 1e6:.2f} MB / {sz / 1048576:.2f} MiB)")
    return sz


def load_2bit(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"JT2B":
            raise ValueError("Invalid JT2B magic")
        ver, jlen = struct.unpack("<II", f.read(8))
        manifest = json.loads(f.read(jlen).decode("utf-8"))
        base = 12 + jlen
        out = {}
        for k, meta in manifest["tensors"].items():
            f.seek(base + meta["offset"])
            raw = f.read(meta["nbytes"])
            if meta["dtype"] == "ternary_2bit":
                pk = np.frombuffer(raw, dtype=np.uint8)
                out[k] = unpack_ternary_2bit(pk, meta["alpha"], meta["shape"])
            elif meta["dtype"] == "fp8_e4m3":
                q = np.frombuffer(raw, dtype=np.uint8)
                out[k] = dequant_fp8_e4m3(q, meta["scale"], meta["shape"])
            else:
                out[k] = np.frombuffer(raw, dtype="<f4").reshape(meta["shape"]).copy()
    return manifest, out


def verify_drift(ckpt_path: str, export_path: str, data_path: str, n_experts: int = None, num_batches: int = 32, n_layers: int = None, d_model: int = None, n_heads: int = None, expert_hidden: int = None):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from jarvis_engine.cuda_engine import eng

    lv, cv, hv, hiv, ev = _resolve_dims(ckpt_path, n_layers, d_model, n_heads, expert_hidden, n_experts)
    B, T = 8, 512
    NT = B * T
    tok = np.load(data_path, mmap_mode="r")
    batches = [np.asarray(tok[i * NT:(i + 1) * NT], dtype=np.int32) for i in range(num_batches)]

    eng.init(B, T, cv, hv, lv, ev, 2, hiv, 50257, VP, 64, 1, 4.5e-4, 0.9, 0.95, 1e-8, 0.1, 1.0, 0.0, 0.01, 0.1, 0.99, 0, 30, 1000, 0.1, 0, 1, 1, 0)
    eng.load_checkpoint(ckpt_path)

    vs_ckpt = np.array(eng.get_scalar_stats()["lsf_vscale_vec"], dtype=np.float32)
    bi_ckpt = np.array(eng.get_expert_biases(), dtype=np.float32)

    # 1. Baseline unpacked int16_sr checkpoint losses (32 batches, deterministic noise=0)
    losses_orig = np.array([float(eng.eval_loss(b)) for b in batches], dtype=np.float64)

    # 2. Replace ONLY ternary projections with decoded packed 2-bit ternary weights (exact alpha)
    manifest, dec = load_2bit(export_path)
    for l in range(lv):
        for p in ("qkv", "out", "w1", "w2"):
            eng.load_ternary_exact_bf16(f"{p}.{l}", dec[f"{p}.{l}"])
    losses_2bit_only = np.array([float(eng.eval_loss(b)) for b in batches], dtype=np.float64)

    # 3. Also replace tok_emb with FP8 E4M3 round-tripped embedding
    eng.load_ternary_exact_bf16("emb", dec["emb"])
    losses_2bit_fp8emb = np.array([float(eng.eval_loss(b)) for b in batches], dtype=np.float64)

    eng.destroy()

    vs_jt2b = np.array([dec[f"lsf_vscale.{l}"][0] for l in range(lv)], dtype=np.float32)
    bi_jt2b = dec["expert_biases"].astype(np.float32)
    vs_diff = float(np.max(np.abs(vs_jt2b - vs_ckpt)))
    bi_diff = float(np.max(np.abs(bi_jt2b - bi_ckpt)))

    d_t = np.abs(losses_2bit_only - losses_orig)
    d_e = np.abs(losses_2bit_fp8emb - losses_orig)
    print(f"[verify_drift] L={lv} C={cv} H={hv} hi={hiv} E={ev} ({num_batches} batches, B={B}, T={T})")
    print(f"  v2 scalars: has_v2={manifest.get('has_v2_scalars')} vscale_max_diff={vs_diff:.3e} bias_max_diff={bi_diff:.3e}")
    print(f"  unpacked int16_sr mean loss   : {losses_orig.mean():.6f}")
    print(f"  packed 2-bit ternary mean loss: {losses_2bit_only.mean():.6f}  | max|diff|={d_t.max():.6e} mean|diff|={d_t.mean():.6e}")
    print(f"  2-bit + FP8 emb mean loss     : {losses_2bit_fp8emb.mean():.6f}  | max|diff|={d_e.max():.6e} mean|diff|={d_e.mean():.6e}")
    return {
        "orig_mean": float(losses_orig.mean()),
        "2bit_only_mean": float(losses_2bit_only.mean()),
        "2bit_only_max_diff": float(d_t.max()),
        "2bit_only_mean_diff": float(d_t.mean()),
        "2bit_fp8emb_mean": float(losses_2bit_fp8emb.mean()),
        "2bit_fp8emb_max_diff": float(d_e.max()),
        "2bit_fp8emb_mean_diff": float(d_e.mean()),
        "vscale_max_diff": vs_diff,
        "bias_max_diff": bi_diff,
        "has_v2_scalars": bool(manifest.get("has_v2_scalars", False)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt_pos", nargs="?")
    p.add_argument("out_pos", nargs="?")
    p.add_argument("--ckpt", default="")
    p.add_argument("--out", default="")
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--d-model", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--expert-hidden", type=int, default=None)
    p.add_argument("--experts", type=int, default=None)
    p.add_argument("--verify-data", default="")
    p.add_argument("--num-batches", type=int, default=32)
    args = p.parse_args()
    ckpt = args.ckpt or args.ckpt_pos
    out = args.out or args.out_pos
    if not ckpt or not out:
        p.error("Provide ckpt and out paths (positional or via --ckpt/--out)")
    export_2bit(ckpt, out, args.experts, args.layers, args.d_model, args.heads, args.expert_hidden)
    if args.verify_data:
        verify_drift(ckpt, out, args.verify_data, args.experts, args.num_batches, args.layers, args.d_model, args.heads, args.expert_hidden)


if __name__ == "__main__":
    main()
