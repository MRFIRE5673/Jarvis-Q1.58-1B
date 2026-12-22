"""Controlled 5M-token ablation ladder (R0 -> R6) for Jarvis-Q1.58 (sm_120a)."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "train_tokens_100m_en.npy")
OUT_DIR = os.path.join(ROOT, "benchmarks", "ablation_r0_r6")

C, H, L, E, K, HI = 1024, 16, 24, 4, 2, 2048
VOCAB, VOCAB_PAD, CHUNK = 50257, 50304, 64
B, T, ACC = 16, 512, 2
NT_MICRO = B * T         # 8,192
NT_STEP = NT_MICRO * ACC # 16,384
EVAL_BATCHES = 32
EVAL_TOKENS = EVAL_BATCHES * NT_MICRO  # 262,144 held-out tail tokens
LR, B2, WD, ND1D, WPCT, SCHED = 6e-4, 0.95, 0.1, 1, 0.03, "wsd"

CONFIGS = [
    {
        "name": "R0_baseline",
        "multiscale_gamma": False,
        "env": {},
    },
    {
        "name": "R1_unfreeze_scalars",
        "multiscale_gamma": True,
        "env": {"JARVIS_UNFREEZE_SCALARS": "1"},
    },
    {
        "name": "R2_rope_first",
        "multiscale_gamma": True,
        "env": {"JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1"},
    },
    {
        "name": "R3_ternary_ste",
        "multiscale_gamma": True,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
        },
    },
    {
        "name": "R4_moe_v3",
        "multiscale_gamma": True,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
            "JARVIS_MOE_V3_FIX": "1",
        },
    },
    {
        "name": "R5_hadamard_nvfp4",
        "multiscale_gamma": True,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
            "JARVIS_MOE_V3_FIX": "1", "JARVIS_HADAMARD_NVFP4": "1",
        },
    },
    {
        "name": "R6a_fused_compact",
        "multiscale_gamma": True,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
            "JARVIS_MOE_V3_FIX": "1", "JARVIS_HADAMARD_NVFP4": "1",
            "JARVIS_FUSED_NOSYNC": "1", "JARVIS_NOSYNC_MOE": "0",
        },
    },
    {
        "name": "R6b_fused_nosync",
        "multiscale_gamma": True,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1", "JARVIS_ROPE_FIRST": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
            "JARVIS_MOE_V3_FIX": "1", "JARVIS_HADAMARD_NVFP4": "1",
            "JARVIS_FUSED_NOSYNC": "1", "JARVIS_NOSYNC_MOE": "1",
        },
    },
    # Isolated checks directly on top of R0 (keeping gamma=log(0.95)->0.4872 & RoPE(ELU+1))
    {
        "name": "I1_unfreeze_only",
        "multiscale_gamma": False,
        "env": {"JARVIS_UNFREEZE_SCALARS": "1"},
    },
    {
        "name": "I2_ternary_ste_only",
        "multiscale_gamma": False,
        "env": {"JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05"},
    },
    {
        "name": "I3_moe_v3_only",
        "multiscale_gamma": False,
        "env": {"JARVIS_MOE_V3_FIX": "1"},
    },
    {
        "name": "I4_win_stack",
        "multiscale_gamma": False,
        "env": {
            "JARVIS_UNFREEZE_SCALARS": "1",
            "JARVIS_PER_EXPERT_ALPHA": "1", "JARVIS_STE_CLIP": "1.5", "JARVIS_EWGS_DELTA": "0.05",
            "JARVIS_MOE_V3_FIX": "1",
            "JARVIS_FUSED_NOSYNC": "1", "JARVIS_NOSYNC_MOE": "0",
        },
    },
]


def query_smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return int(p[0]), int(p[1]), float(p[2])
    except Exception:
        return -1, -1, -1.0


def init_weights(eng, multiscale_gamma=False, seed=0, std=0.02):
    r = np.random.default_rng(seed)
    n = lambda *s: r.standard_normal(s, dtype=np.float32) * std
    eng.load_weight("emb", n(VOCAB_PAD, C))
    eng.load_weight("final_norm", np.ones(C, np.float32))
    if multiscale_gamma:
        # Log-spaced multi-scale head decays spanning gamma in [0.80, 0.999]
        g = 1.0 - np.geomspace(0.20, 0.001, H, dtype=np.float32)
        g_raw = np.log(g / (1.0 - g)).astype(np.float32)
    else:
        g_raw = np.full(H, np.log(0.95), np.float32)
    for l in range(L):
        eng.load_weight(f"qkv.{l}", n(3 * C, C))
        eng.load_weight(f"out.{l}", n(C, C))
        eng.load_weight(f"w1.{l}", n(E * HI, C))
        eng.load_weight(f"w2.{l}", n(E * C, HI))
        eng.load_weight(f"norm1.{l}", np.ones(C, np.float32))
        eng.load_weight(f"norm2.{l}", np.ones(C, np.float32))
        eng.load_weight(f"gamma.{l}", g_raw.copy())
        eng.load_weight(f"lsf_vscale.{l}", np.ones(1, np.float32))
        eng.load_weight(f"router.{l}", n(E, C))


def run_worker(args):
    sys.path.insert(0, ROOT)
    # Fixed base S2 + NVFP4 + WSD settings
    os.environ["JARVIS_NVFP4"] = "1"
    os.environ["JARVIS_NVFP4_BWD"] = "1"
    os.environ["JARVIS_MOE_SPARSE"] = "1"
    os.environ["JARVIS_ACTIVATION"] = "relu2"
    os.environ["JARVIS_AUX_FREE"] = "1"
    os.environ["JARVIS_ROUTER_NOISE"] = "0.1"
    os.environ["JARVIS_OPT_FMT"] = "int8_blk256"
    os.environ["JARVIS_WEIGHT_FMT"] = "int16_sr"
    os.environ["JARVIS_GRAD_FMT"] = "bf16"
    # Reset experiment flags before applying cfg env
    for k in (
        "JARVIS_UNFREEZE_SCALARS", "JARVIS_ROPE_FIRST", "JARVIS_PER_EXPERT_ALPHA",
        "JARVIS_STE_CLIP", "JARVIS_EWGS_DELTA", "JARVIS_MOE_V3_FIX",
        "JARVIS_HADAMARD_NVFP4", "JARVIS_FUSED_NOSYNC", "JARVIS_NOSYNC_MOE",
        "JARVIS_MOE_CAP_PAD",
    ):
        os.environ.pop(k, None)
    cfg_map = {c["name"]: c for c in CONFIGS}
    cfg = cfg_map[args.name]
    for k, v in cfg["env"].items():
        os.environ[k] = str(v)

    base_smi, _, base_temp = query_smi()
    peak_smi, max_temp = base_smi, base_temp
    stop_evt = threading.Event()

    def sampler():
        nonlocal peak_smi, max_temp
        while not stop_evt.is_set():
            u, _, tp = query_smi()
            if u > peak_smi:
                peak_smi = u
            if tp > max_temp:
                max_temp = tp
            stop_evt.wait(0.25)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    from jarvis_engine.cuda_engine import eng

    tok = np.load(DATA_PATH, mmap_mode="r")
    eval_start = len(tok) - EVAL_TOKENS
    n_blocks = eval_start // NT_STEP
    order = np.random.default_rng(1).permutation(n_blocks)

    warm = max(1, min(1000, int(round(WPCT * args.steps))))
    decay = max(args.steps, warm + 1)
    sched_mode = 1 if SCHED == "wsd" else 0

    res = {
        "name": args.name, "steps": args.steps, "env": cfg["env"],
        "multiscale_gamma": cfg["multiscale_gamma"],
        "status": "running", "nan_inf_detected": False,
        "losses_sampled": {},
    }
    try:
        eng.init(
            B, T, C, H, L, E, K, HI, VOCAB, VOCAB_PAD, CHUNK, ACC,
            LR, 0.9, B2, 1e-8, WD, 1.0,
            0.01, 0.01, 0.1, 0.99, 0,
            warm, decay, 0.1, 0, sched_mode, ND1D,
        )
        init_weights(eng, multiscale_gamma=cfg["multiscale_gamma"], seed=0)
        res["scalar_init"] = dict(eng.get_scalar_stats())
        eng.capture_graph()

        ema = None
        t0 = time.perf_counter()
        t_steady = None
        steady_step = min(30, max(1, args.steps // 5))
        max_gn = 0.0
        last20 = []

        for i in range(args.steps):
            b0 = int(order[i]) * NT_STEP
            batch = np.asarray(tok[b0:b0 + NT_STEP], dtype=np.int32)
            loss = float(eng.train_step(batch))
            if not np.isfinite(loss):
                res["nan_inf_detected"] = True
                res["status"] = f"nonfinite_loss_{i}"
                break
            ginfo = eng.get_grad_norm_sq()
            gns = float(ginfo["grad_norm_sq"])
            if not np.isfinite(gns) or not np.isfinite(float(ginfo["clip_coef"])):
                res["nan_inf_detected"] = True
                res["status"] = f"nonfinite_grad_{i}"
                break
            gn = float(np.sqrt(max(gns, 0.0)))
            if gn > max_gn:
                max_gn = gn
            ema = loss if ema is None else 0.98 * ema + 0.02 * loss
            last20.append(loss)
            if len(last20) > 20:
                last20.pop(0)

            sn = i + 1
            if sn == steady_step:
                t_steady = time.perf_counter()
            if sn in (1, 10, 50, 100, 200, int(round(0.80 * args.steps)), args.steps):
                el = time.perf_counter() - t0
                res["losses_sampled"][str(sn)] = {"loss": loss, "ema": ema, "gn": gn, "lr": float(ginfo["lr"])}
                if sn in (1, 100, 200, args.steps):
                    print(f"[{args.name}] step {sn:>3}/{args.steps} loss={loss:.4f} ema={ema:.4f} gn={gn:.3f} {(sn*NT_STEP)/max(el,1e-9):,.0f} tok/s", flush=True)
            if max_temp >= 80.0:
                res["status"] = f"thermal_abort_{max_temp:.1f}C"
                break

        t1 = time.perf_counter()
        if res["status"] == "running":
            res["status"] = "ok"
        res["overall_tok_s"] = (args.steps * NT_STEP) / max(t1 - t0, 1e-9)
        res["steady_tok_s"] = ((args.steps - steady_step) * NT_STEP) / max(t1 - t_steady, 1e-9) if t_steady else res["overall_tok_s"]
        res["ema_final"] = ema
        res["last20_mean"] = float(np.mean(last20)) if last20 else None
        res["max_grad_norm"] = max_gn
        res["ternary_stats"] = dict(eng.get_ternary_stats())
        res["scalar_final"] = dict(eng.get_scalar_stats())
        if res["ternary_stats"].get("nonfinite"):
            res["nan_inf_detected"] = True

        if res["status"] == "ok" and not args.skip_eval:
            ev = [
                float(eng.eval_loss(np.asarray(tok[eval_start + k * NT_MICRO:eval_start + (k + 1) * NT_MICRO], dtype=np.int32)))
                for k in range(EVAL_BATCHES)
            ]
            res["eval32_loss"] = float(np.mean(ev))
            print(f"[{args.name}] eval32={res['eval32_loss']:.4f} | ema={ema:.4f} | steady={res['steady_tok_s']:,.0f} tok/s | max_gn={max_gn:.2f}", flush=True)
        eng.destroy()
    except Exception as exc:
        res["status"] = f"error: {exc}"
        print(f"[{args.name}] FAILED: {exc}", flush=True)
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        res["nvidia_smi_peak_mib"] = peak_smi
        res["max_gpu_temp_c"] = max_temp
        os.makedirs(OUT_DIR, exist_ok=True)
        op = os.path.join(OUT_DIR, f"{args.name}.json")
        with open(op, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[{args.name}] saved -> {op} (status={res['status']})", flush=True)


def run_suite(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    selected = [c for c in CONFIGS if (not args.only or c["name"] in args.only.split(","))]
    steps = args.steps if args.steps > 0 else (10 if args.smoke else 305)
    results = []
    for cfg in selected:
        print(f"\n=== {cfg['name']} (steps={steps}) ===", flush=True)
        cmd = [sys.executable, __file__, "--worker", "--name", cfg["name"], "--steps", str(steps)]
        if args.smoke or args.skip_eval:
            cmd.append("--skip-eval")
        subprocess.run(cmd, check=False)
        p = os.path.join(OUT_DIR, f"{cfg['name']}.json")
        if os.path.exists(p):
            results.append(json.load(open(p, encoding="utf-8")))

    base_ev = next((r.get("eval32_loss") for r in results if r["name"] == "R0_baseline"), None)
    print("\n| Config | Peak VRAM MiB | Steady tok/s | Max GN | NaN/Inf | Ternary {-1,0,+1} % | Final EMA | Eval32 | dEval32 |")
    print("|---|---:|---:|---:|:---:|---|---:|---:|---:|")
    for r in results:
        ts = r.get("ternary_stats") or {}
        t_str = f"{ts.get('neg1_pct',0):.1f}/{ts.get('zero_pct',0):.1f}/{ts.get('pos1_pct',0):.1f}" if ts else "-"
        ev = r.get("eval32_loss")
        dev = f"{ev - base_ev:+.4f}" if (ev is not None and base_ev is not None) else "-"
        ev_s = f"{ev:.4f}" if ev is not None else "-"
        ema_s = f"{r['ema_final']:.4f}" if r.get("ema_final") is not None else "-"
        print(f"| {r['name']} | {r.get('nvidia_smi_peak_mib','-')} | {r.get('steady_tok_s',0):,.0f} | {r.get('max_grad_norm',0):.2f} | {'YES' if r.get('nan_inf_detected') else 'no'} | {t_str} | {ema_s} | {ev_s} | {dev} |")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--name", default="")
    p.add_argument("--only", default="")
    p.add_argument("--steps", type=int, default=0)
    args = p.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
