"""Controlled 5M-token industry-standard hyperparameter sweep on S2 main engine."""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "train_tokens_100m_en.npy")
OUT_DIR = os.path.join(ROOT, "benchmarks", "industry_sweep")

C, H, L, E, K, HI = 1024, 16, 24, 4, 2, 2048
VOCAB, VOCAB_PAD, CHUNK = 50257, 50304, 64
B, T = 16, 512
NT_MICRO = B * T  # 8,192 tok/microbatch
EVAL_BATCHES = 32
EVAL_TOKENS = EVAL_BATCHES * NT_MICRO  # 262,144 held-out tokens at end of file

BASE_RUNS = [
    {"name": "1_baseline",       "lr": 3e-5,   "b2": 0.999, "wd": 0.01, "nd1d": 0, "wpct": 0.03, "sched": "cosine", "acc": 2, "steps": 305},
    {"name": "2_adamw_1dmask",   "lr": 3e-5,   "b2": 0.95,  "wd": 0.1,  "nd1d": 1, "wpct": 0.03, "sched": "cosine", "acc": 2, "steps": 305},
    {"name": "3_lr_1.5e-4",      "lr": 1.5e-4, "b2": 0.95,  "wd": 0.1,  "nd1d": 1, "wpct": 0.03, "sched": "cosine", "acc": 2, "steps": 305},
    {"name": "4_lr_3e-4",        "lr": 3e-4,   "b2": 0.95,  "wd": 0.1,  "nd1d": 1, "wpct": 0.03, "sched": "cosine", "acc": 2, "steps": 305},
    {"name": "5_lr_6e-4",        "lr": 6e-4,   "b2": 0.95,  "wd": 0.1,  "nd1d": 1, "wpct": 0.03, "sched": "cosine", "acc": 2, "steps": 305},
    {"name": "6_lr_1e-3_w10",    "lr": 1e-3,   "b2": 0.95,  "wd": 0.1,  "nd1d": 1, "wpct": 0.10, "sched": "cosine", "acc": 2, "steps": 305},
]


def query_smi():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        p = [x.strip() for x in out.split(",")]
        return int(p[0]), int(p[1]), float(p[2])
    except Exception:
        return -1, -1, -1.0


def init_weights(eng, seed=0, std=0.02):
    r = np.random.default_rng(seed)
    n = lambda *s: r.standard_normal(s, dtype=np.float32) * std
    eng.load_weight("emb", n(VOCAB_PAD, C))
    eng.load_weight("final_norm", np.ones(C, np.float32))
    for l in range(L):
        eng.load_weight(f"qkv.{l}", n(3 * C, C))
        eng.load_weight(f"out.{l}", n(C, C))
        eng.load_weight(f"w1.{l}", n(E * HI, C))
        eng.load_weight(f"w2.{l}", n(E * C, HI))
        eng.load_weight(f"norm1.{l}", np.ones(C, np.float32))
        eng.load_weight(f"norm2.{l}", np.ones(C, np.float32))
        eng.load_weight(f"gamma.{l}", np.full(H, np.log(0.95), np.float32))
        eng.load_weight(f"router.{l}", n(E, C))


def run_worker(args):
    sys.path.insert(0, ROOT)
    os.environ["JARVIS_NVFP4"] = "1"
    os.environ["JARVIS_NVFP4_BWD"] = "1"
    os.environ["JARVIS_MOE_SPARSE"] = "1"
    os.environ["JARVIS_ACTIVATION"] = "relu2"
    os.environ["JARVIS_AUX_FREE"] = "1"
    os.environ["JARVIS_ROUTER_NOISE"] = "0.1"
    os.environ["JARVIS_OPT_FMT"] = "int8_blk256"
    os.environ["JARVIS_WEIGHT_FMT"] = "int16_sr"
    os.environ["JARVIS_GRAD_FMT"] = "bf16"

    base_smi, _, base_temp = query_smi()
    peak_smi = base_smi
    max_temp = base_temp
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

    nt_step = NT_MICRO * args.acc
    tok = np.load(DATA_PATH, mmap_mode="r")
    # Reserve final 32 * 8192 = 262,144 tokens strictly for held-out eval32
    eval_start = len(tok) - EVAL_TOKENS
    n_blocks16k = eval_start // 16384
    order16k = np.random.default_rng(1).permutation(n_blocks16k)

    warm = max(1, min(1000, int(round(args.wpct * args.steps))))
    decay = max(args.steps, warm + 1)
    sched_mode = 1 if args.sched == "wsd" else 0

    res = {
        "name": args.name, "lr": args.lr, "beta2": args.b2, "wd": args.wd,
        "no_decay_1d": args.nd1d, "warmup_pct": args.wpct, "warmup_steps": warm,
        "sched": args.sched, "acc": args.acc, "steps": args.steps,
        "tok_per_step": nt_step, "total_tokens": args.steps * nt_step,
        "status": "running", "nan_inf_detected": False,
        "losses_sampled": {}, "lr_trace": {},
    }

    try:
        eng.init(
            B, T, C, H, L, E, K, HI, VOCAB, VOCAB_PAD, CHUNK, args.acc,
            args.lr, 0.9, args.b2, 1e-8, args.wd, 1.0,
            0.01, 0.01, 0.1, 0.99, 0,
            warm, decay, 0.1, 0, sched_mode, args.nd1d,
        )
        init_weights(eng, seed=0)
        eng.capture_graph()

        ema = None
        t0 = time.perf_counter()
        t_steady = None
        steady_step = min(30, max(1, args.steps // 5))
        max_gn = 0.0
        last20 = []

        for i in range(args.steps):
            if args.acc == 2:
                b0 = int(order16k[i]) * 16384
                batch = np.asarray(tok[b0:b0 + 16384], dtype=np.int32)
            else:
                # Concatenate two consecutive 16k blocks -> exact same token stream as acc=2!
                b0 = int(order16k[2 * i]) * 16384
                b1 = int(order16k[2 * i + 1]) * 16384
                batch = np.concatenate([tok[b0:b0 + 16384], tok[b1:b1 + 16384]]).astype(np.int32, copy=False)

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
            lr_cur = float(ginfo["lr"])

            ema = loss if ema is None else 0.98 * ema + 0.02 * loss
            last20.append(loss)
            if len(last20) > 20:
                last20.pop(0)

            sn = i + 1
            if sn == steady_step:
                t_steady = time.perf_counter()
            stable_end = max(warm, int(round(0.80 * args.steps)))
            mid_cool = (stable_end + args.steps) // 2
            if sn in (1, warm, 50, 100, 152, 200, stable_end, mid_cool, args.steps):
                el = time.perf_counter() - t0
                res["losses_sampled"][str(sn)] = {"loss": loss, "ema": ema, "lr": lr_cur, "gn": gn}
                res["lr_trace"][str(sn)] = lr_cur
                if sn in (1, 100, 200, args.steps) or (args.sched == "wsd" and sn in (warm, stable_end, mid_cool)):
                    print(f"[{args.name}] step {sn:>3}/{args.steps} loss={loss:.4f} ema={ema:.4f} gn={gn:.3f} lr={lr_cur:.2e} {(sn*nt_step)/max(el,1e-9):,.0f} tok/s", flush=True)
            if max_temp >= 80.0:
                res["status"] = f"thermal_abort_{max_temp:.1f}C"
                break

        t1 = time.perf_counter()
        if res["status"] == "running":
            res["status"] = "ok"
        res["overall_tok_s"] = (args.steps * nt_step) / max(t1 - t0, 1e-9)
        res["steady_tok_s"] = ((args.steps - steady_step) * nt_step) / max(t1 - t_steady, 1e-9) if t_steady else res["overall_tok_s"]
        res["ema_final"] = ema
        res["last20_mean"] = float(np.mean(last20)) if last20 else None
        res["max_grad_norm"] = max_gn
        res["ternary_stats"] = dict(eng.get_ternary_stats())
        if res["ternary_stats"].get("nonfinite"):
            res["nan_inf_detected"] = True

        # Strictly held-out 32-batch deterministic eval loss (noise=0, unscaled)
        if res["status"] == "ok":
            ev = [
                float(eng.eval_loss(np.asarray(tok[eval_start + k * NT_MICRO:eval_start + (k + 1) * NT_MICRO], dtype=np.int32)))
                for k in range(EVAL_BATCHES)
            ]
            res["eval32_loss"] = float(np.mean(ev))
            print(f"[{args.name}] held-out eval32 = {res['eval32_loss']:.4f} | steady={res['steady_tok_s']:,.0f} tok/s | max_gn={max_gn:.2f}", flush=True)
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


def launch_cfg(cfg, steps_override=0):
    print(f"\n=== Running {cfg['name']} (lr={cfg['lr']:g}, b2={cfg['b2']}, wd={cfg['wd']}, nd1d={cfg['nd1d']}, wpct={cfg['wpct']}, sched={cfg['sched']}, acc={cfg['acc']}) ===", flush=True)
    steps = steps_override or cfg["steps"]
    cmd = [
        sys.executable, __file__, "--worker",
        "--name", cfg["name"], "--lr", str(cfg["lr"]), "--b2", str(cfg["b2"]),
        "--wd", str(cfg["wd"]), "--nd1d", str(cfg["nd1d"]), "--wpct", str(cfg["wpct"]),
        "--sched", cfg["sched"], "--acc", str(cfg["acc"]), "--steps", str(steps),
    ]
    subprocess.run(cmd, check=False)
    p = os.path.join(OUT_DIR, f"{cfg['name']}.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def run_suite(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.smoke:
        # Quick 20-step smoke check for baseline + WSD LR curve verification
        launch_cfg(BASE_RUNS[0], steps_override=10)
        wsd_smoke = {"name": "smoke_wsd", "lr": 3e-4, "b2": 0.95, "wd": 0.1, "nd1d": 1, "wpct": 0.10, "sched": "wsd", "acc": 2, "steps": 20}
        launch_cfg(wsd_smoke, steps_override=20)
        return

    results = {}
    for cfg in BASE_RUNS:
        r = launch_cfg(cfg, steps_override=args.steps_override)
        if r:
            results[cfg["name"]] = r

    # Pick best LR strictly among runs 3-5 by eval32_loss (finite & status=ok)
    cands = []
    for k in ("3_lr_1.5e-4", "4_lr_3e-4", "5_lr_6e-4"):
        r = results.get(k)
        if r and r.get("status") == "ok" and not r.get("nan_inf_detected") and r.get("eval32_loss") is not None:
            cands.append((r["eval32_loss"], r["lr"], k))
    if not cands:
        print("[suite] No valid candidate among runs 3-5; defaulting best LR to 3e-4", flush=True)
        best_lr, best_name = 3e-4, "fallback_3e-4"
    else:
        cands.sort()
        _, best_lr, best_name = cands[0]
    print(f"\n[suite] Best LR from runs 3-5: {best_lr:g} ({best_name})", flush=True)

    run7 = {"name": f"7_wsd_{best_lr:.2g}".replace("+", ""), "lr": best_lr, "b2": 0.95, "wd": 0.1, "nd1d": 1, "wpct": 0.03, "sched": "wsd", "acc": 2, "steps": 305}
    scaled_lr = best_lr * math.sqrt(2.0)
    run8 = {"name": f"8_bs32k_{scaled_lr:.2g}".replace("+", ""), "lr": scaled_lr, "b2": 0.95, "wd": 0.1, "nd1d": 1, "wpct": 0.03, "sched": "cosine", "acc": 4, "steps": 152}
    launch_cfg(run7, steps_override=args.steps_override)
    launch_cfg(run8, steps_override=args.steps_override)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--name", default="")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--b2", type=float, default=0.999)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--nd1d", type=int, default=0)
    p.add_argument("--wpct", type=float, default=0.03)
    p.add_argument("--sched", default="cosine")
    p.add_argument("--acc", type=int, default=2)
    p.add_argument("--steps", type=int, default=305)
    p.add_argument("--steps-override", type=int, default=0)
    args = p.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
