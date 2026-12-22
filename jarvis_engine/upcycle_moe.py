"""Sparse MoE upcycling utility: warm-start E=8 / E=12 / E=16 Jarvis checkpoints from E=4.

Supports arbitrary target_e divisible by src_e (default src_e=4 -> target_e in {8, 12, 16}):
  - E=4 -> E=8  (~1.01B untied / 957.7M tied, k=2, router scale 1/2, equiv -ln(2)=-0.6931)
  - E=4 -> E=12 (~1.41B untied / 1,360.4M tied, k=3, router scale 1/3, equiv -ln(3)=-1.0986)
  - E=4 -> E=16 (~1.81B untied / 1,763.2M tied, k=4, router scale 1/4, equiv -ln(4)=-1.3863)

Clones each source expert into k experts with independent Gaussian perturbation
sigma = sigma_frac * alpha (alpha = per-tensor AbsMean), symmetrically scales router
rows by 1/k, repeats expert Adam moments k times, and scales router moments (1/k, 1/k^2).
"""
import argparse
import os
import struct
import numpy as np

L = 24
C = 1024
H = 16
HI = 2048
VP = 50304


def _read_f32(f, count):
    arr = np.fromfile(f, dtype="<f4", count=count)
    if arr.size != count:
        raise ValueError(f"Truncated checkpoint read: expected {count}, got {arr.size}")
    return arr


def upcycle_moe(
    src_ckpt: str,
    dst_ckpt: str,
    target_e: int = 8,
    src_e: int = 4,
    sigma_frac: float = 0.01,
    seed: int = 42,
    reset_adam: bool = False,
):
    if target_e < src_e or target_e % src_e != 0:
        raise ValueError(f"target_e ({target_e}) must be a positive multiple of src_e ({src_e})")
    if target_e > 16:
        raise ValueError(f"target_e ({target_e}) exceeds engine limit E_MAX=16")
    k = target_e // src_e
    if k == 1:
        raise ValueError(f"Nothing to upcycle for src_e={src_e} -> target_e={target_e}")

    file_bytes = os.path.getsize(src_ckpt)
    core_floats = VP * C + C + L * (3 * C * C + C * C + src_e * HI * C + src_e * C * HI + 2 * C + H)
    router_floats = L * src_e * C
    adam_floats = VP * C + C + L * (3 * C * C + C * C + src_e * HI * C + src_e * C * HI + src_e * C)
    full_bytes = 4 + (core_floats + router_floats + 2 * adam_floats) * 4
    has_adam = (file_bytes == full_bytes)
    if not has_adam and file_bytes != 4 + (core_floats + router_floats) * 4:
        raise ValueError(f"Unexpected E={src_e} checkpoint size: {file_bytes} (expected {full_bytes})")

    r_scale = np.float32(1.0 / k)
    v_scale = np.float32(1.0 / (k * k))
    logit_equiv = float(-np.log(float(k)))

    rng = np.random.default_rng(seed)
    tmp_path = dst_ckpt + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(dst_ckpt)), exist_ok=True)

    with open(src_ckpt, "rb") as fin, open(tmp_path, "wb") as fout:
        step = struct.unpack("<i", fin.read(4))[0]
        fout.write(struct.pack("<i", 0 if reset_adam else step))

        # tok_emb + final_norm
        _read_f32(fin, VP * C).tofile(fout)
        _read_f32(fin, C).tofile(fout)

        # per-layer weights
        for _ in range(L):
            _read_f32(fin, 3 * C * C).tofile(fout)  # qkv
            _read_f32(fin, C * C).tofile(fout)      # out

            w1 = _read_f32(fin, src_e * HI * C).reshape(src_e, HI, C)
            sig1 = np.float32(sigma_frac * float(np.mean(np.abs(w1))))
            w1_out = np.empty((target_e, HI, C), dtype="<f4")
            for e in range(src_e):
                for j in range(k):
                    w1_out[k * e + j] = w1[e] + rng.standard_normal((HI, C), dtype=np.float32) * sig1
            w1_out.tofile(fout)
            del w1, w1_out

            w2 = _read_f32(fin, src_e * C * HI).reshape(src_e, C, HI)
            sig2 = np.float32(sigma_frac * float(np.mean(np.abs(w2))))
            w2_out = np.empty((target_e, C, HI), dtype="<f4")
            for e in range(src_e):
                for j in range(k):
                    w2_out[k * e + j] = w2[e] + rng.standard_normal((C, HI), dtype=np.float32) * sig2
            w2_out.tofile(fout)
            del w2, w2_out

            _read_f32(fin, C).tofile(fout)  # norm1
            _read_f32(fin, C).tofile(fout)  # norm2
            _read_f32(fin, H).tofile(fout)  # gamma_raw

        # router weights [E, C] -> repeat k times & scale symmetrically by 1/k
        for _ in range(L):
            r = _read_f32(fin, src_e * C).reshape(src_e, C)
            np.repeat(r * r_scale, k, axis=0).astype("<f4").tofile(fout)

        # Adam moments
        if has_adam and not reset_adam:
            _read_f32(fin, VP * C).tofile(fout)  # emb m
            _read_f32(fin, VP * C).tofile(fout)  # emb v
            for _ in range(L):
                _read_f32(fin, 3 * C * C).tofile(fout); _read_f32(fin, 3 * C * C).tofile(fout)  # qkv m,v
                _read_f32(fin, C * C).tofile(fout);     _read_f32(fin, C * C).tofile(fout)      # out m,v
                m1 = _read_f32(fin, src_e * HI * C).reshape(src_e, HI, C)
                v1 = _read_f32(fin, src_e * HI * C).reshape(src_e, HI, C)
                np.repeat(m1, k, axis=0).astype("<f4").tofile(fout)
                np.repeat(v1, k, axis=0).astype("<f4").tofile(fout)
                del m1, v1
                m2 = _read_f32(fin, src_e * C * HI).reshape(src_e, C, HI)
                v2 = _read_f32(fin, src_e * C * HI).reshape(src_e, C, HI)
                np.repeat(m2, k, axis=0).astype("<f4").tofile(fout)
                np.repeat(v2, k, axis=0).astype("<f4").tofile(fout)
                del m2, v2
                mr = _read_f32(fin, src_e * C).reshape(src_e, C)
                vr = _read_f32(fin, src_e * C).reshape(src_e, C)
                np.repeat(mr * r_scale, k, axis=0).astype("<f4").tofile(fout)
                np.repeat(vr * v_scale, k, axis=0).astype("<f4").tofile(fout)
            _read_f32(fin, C).tofile(fout)  # final_norm m
            _read_f32(fin, C).tofile(fout)  # final_norm v
        else:
            zeros_chunk = np.zeros(2 * 1024 * 1024, dtype="<f4")
            dst_adam_floats = VP * C + C + L * (3 * C * C + C * C + target_e * HI * C + target_e * C * HI + target_e * C)
            rem = 2 * dst_adam_floats
            while rem > 0:
                take = min(rem, zeros_chunk.size)
                zeros_chunk[:take].tofile(fout)
                rem -= take

    os.replace(tmp_path, dst_ckpt)
    untied_b = (2 * VP * C + C + L * (4 * C * C + 2 * target_e * HI * C + target_e * C + 2 * C + H + 1)) / 1e9
    print(
        f"[upcycle] E={src_e} -> E={target_e} (k={k}, ~{untied_b:.2f}B untied): "
        f"{src_ckpt} (step={step}) -> {dst_ckpt} "
        f"(sigma={sigma_frac}*alpha, router_scale=1/{k} [equiv -ln({k})={logit_equiv:.4f}], "
        f"reset_adam={reset_adam}, size={os.path.getsize(dst_ckpt)/1048576:.1f} MiB)"
    )


def upcycle_e4_to_e8(
    src_ckpt: str,
    dst_ckpt: str,
    sigma_frac: float = 0.01,
    seed: int = 42,
    reset_adam: bool = False,
    src_e: int = 4,
    dst_e: int = 8,
):
    return upcycle_moe(src_ckpt, dst_ckpt, target_e=dst_e, src_e=src_e,
                       sigma_frac=sigma_frac, seed=seed, reset_adam=reset_adam)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", help="Source FP32 checkpoint (default E=4)")
    p.add_argument("dst", help="Destination upcycled FP32 checkpoint")
    p.add_argument("--src-e", type=int, default=4)
    p.add_argument("--target-e", type=int, default=8, choices=[8, 12, 16])
    p.add_argument("--sigma-frac", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reset-adam", action="store_true")
    args = p.parse_args()
    upcycle_moe(args.src, args.dst, target_e=args.target_e, src_e=args.src_e,
                sigma_frac=args.sigma_frac, seed=args.seed, reset_adam=args.reset_adam)


if __name__ == "__main__":
    main()
