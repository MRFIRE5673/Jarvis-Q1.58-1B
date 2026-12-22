"""Controlled hyperparameter & MoE scaling sweep on the main S2 engine."""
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
OUT_DIR = os.path.join(ROOT, "benchmarks", "s2_scaling")
CKPT_E4 = os.path.join(ROOT, "data", "s2_e4_step1000.ckpt")
CKPT_E8_SCRATCH = os.path.join(ROOT, "data", "s2_e8_step1000.ckpt")
CKPT_E8_UP = os.path.join(ROOT, "data", "s2_e8_upcycled_init.ckpt")
CKPT_E8_WARM = os.path.join(ROOT, "data", "s2_e8_warm500.ckpt")

C, H, L, K, HI = 1024, 16, 24, 2, 2048
VOCAB, VOCAB_PAD, CHUNK = 50257, 50304, 64

CONFIGS = [
    {"name": "1_S2_base_E4_B8_T512_a2",   "E": 4, "B": 8,  "T": 512,  "acc": 2, "lr": 2e-5,   "steps": 1000, "load": "",         "save": CKPT_E4,         "lr_off": 0,    "data_off": 0,    "warm": 30, "decay": 1000},
    {"name": "2_S2_long_E4_B8_T1024_a1",  "E": 4, "B": 8,  "T": 1024, "acc": 1, "lr": 2e-5,   "steps": 1000, "load": "",         "save": "",              "lr_off": 0,    "data_off": 0,    "warm": 30, "decay": 1000},
    {"name": "3_S2_bigB_E4_B16_T512_a1",  "E": 4, "B": 16, "T": 512,  "acc": 1, "lr": 2e-5,   "steps": 1000, "load": "",         "save": "",              "lr_off": 0,    "data_off": 0,    "warm": 30, "decay": 1000},
    {"name": "4_S2_lr3e5_E4_B16_T512_a2", "E": 4, "B": 16, "T": 512,  "acc": 2, "lr": 3e-5,   "steps": 1000, "load": "",         "save": "",              "lr_off": 0,    "data_off": 0,    "warm": 30, "decay": 1000},
    {"name": "5_S2_moe_E8_B8_T512_a2",    "E": 8, "B": 8,  "T": 512,  "acc": 2, "lr": 2e-5,   "steps": 1000, "load": "",         "save": CKPT_E8_SCRATCH, "lr_off": 0,    "data_off": 0,    "warm": 30, "decay": 1000},
    {"name": "6_S2_upcycle_E8_warm500",   "E": 8, "B": 8,  "T": 512,  "acc": 2, "lr": 1.5e-5, "steps": 500,  "load": CKPT_E8_UP, "save": CKPT_E8_WARM,    "lr_off": 1000, "data_off": 1000, "warm": 15, "decay": 500},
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


def init_weights(eng, E, seed=0, std=0.02):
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
    # Rely on S2 defaults (no env override needed except NVFP4 / sparse / relu2 / aux_free)
    os.environ["JARVIS_NVFP4"] = "1"
    os.environ["JARVIS_NVFP4_BWD"] = "1"
    os.environ["JARVIS_MOE_SPARSE"] = "1"
    os.environ["JARVIS_ACTIVATION"] = "relu2"
    os.environ["JARVIS_AUX_FREE"] = "1"
    os.environ["JARVIS_ROUTER_NOISE"] = "0.1"
    # Verify unset S2 defaults take effect by popping format vars!
    for k in ("JARVIS_OPT_FMT", "JARVIS_WEIGHT_FMT", "JARVIS_GRAD_FMT"):
        os.environ.pop(k, None)

    base_smi, tot_smi, base_temp = query_smi()
    peak_smi = base_smi
    max_temp = base_temp
    stop_evt = threading.Event()

    def sampler():
        nonlocal peak_smi, max_temp
        while not stop_evt.is_set():
            u, _, tp = query_smi()
            if u > peak_smi: peak_smi = u
            if tp > max_temp: max_temp = tp
            stop_evt.wait(0.25)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    from jarvis_engine.cuda_engine import eng
    nt_step = args.B * args.T * args.acc
    tok = np.load(DATA_PATH, mmap_mode="r")
    order = np.random.default_rng(1).permutation(len(tok) // 8192 - 4)

    res = {
        "name": args.name, "E": args.E, "B": args.B, "T": args.T, "acc": args.acc,
        "lr": args.lr, "steps": args.steps, "tok_per_step": nt_step,
        "load": args.load, "save": args.save, "status": "running",
        "nan_inf_detected": False, "nvidia_smi_base_mib": base_smi,
        "losses_sampled": {},
    }

    try:
        eng.init(
            args.B, args.T, C, H, L, args.E, K, HI, VOCAB, VOCAB_PAD, CHUNK, args.acc,
            args.lr, 0.9, 0.999, 1e-8, 0.01, 1.0,
            0.0, 0.01, 0.1, 0.99, 0,
            args.warm, args.decay, 0.1, args.lr_off,
        )
        if args.load:
            eng.load_checkpoint(args.load)
            # Also evaluate step-0 deterministic loss right after load (32 batches of 4096 tok)
            ev = [float(eng.eval_loss(np.asarray(tok[k * (args.B * args.T):(k + 1) * (args.B * args.T)], dtype=np.int32))) for k in range(32)]
            res["post_load_eval32_loss"] = float(np.mean(ev))
            print(f"[{args.name}] post-load eval32 loss = {res['post_load_eval32_loss']:.4f}", flush=True)
        else:
            init_weights(eng, args.E, seed=0)

        vfi = dict(eng.get_vram_format_info())
        res["vram_fmt_info"] = vfi
        print(f"[{args.name}] format={vfi['opt_fmt']}/{vfi['weight_fmt']}/{vfi['grad_fmt']} params={vfi['trainable_params']:,} owg={vfi['total_owg_mib']:.1f}MiB", flush=True)
        eng.capture_graph()

        ema = None
        t0 = time.perf_counter()
        t_steady = None
        steady_step = min(50, max(1, args.steps // 4))
        last_losses = []
        max_gn = 0.0

        for i in range(args.steps):
            b = int(order[args.data_off + i])
            start = b * 8192
            batch = np.asarray(tok[start:start + nt_step], dtype=np.int32)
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
            if gn > max_gn: max_gn = gn

            ema = loss if ema is None else 0.98 * ema + 0.02 * loss
            last_losses.append(loss)
            if len(last_losses) > 50: last_losses.pop(0)
            sn = i + 1
            if sn == steady_step: t_steady = time.perf_counter()
            if sn in (1, 50, 200, 500, 1000) or sn == args.steps:
                el = time.perf_counter() - t0
                res["losses_sampled"][str(sn)] = {"loss": loss, "ema": ema, "tok_s": (sn * nt_step) / max(el, 1e-9)}
                print(f"[{args.name}] step {sn:>4}/{args.steps} loss={loss:.4f} ema={ema:.4f} gn={gn:.3f} lr={ginfo['lr']:.2e} {(sn*nt_step)/max(el,1e-9):,.0f} tok/s", flush=True)
            if max_temp >= 80.0:
                res["status"] = f"thermal_abort_{max_temp:.1f}C"
                break

        t1 = time.perf_counter()
        if res["status"] == "running": res["status"] = "ok"
        res["overall_tok_s"] = (args.steps * nt_step) / max(t1 - t0, 1e-9)
        res["steady_tok_s"] = ((args.steps - steady_step) * nt_step) / max(t1 - t_steady, 1e-9) if t_steady else res["overall_tok_s"]
        res["ema_final"] = ema
        res["last50_loss_mean"] = float(np.mean(last_losses)) if last_losses else None
        res["max_grad_norm"] = max_gn
        res["ternary_stats"] = dict(eng.get_ternary_stats())
        if res["ternary_stats"].get("nonfinite"):
            res["nan_inf_detected"] = True

        if args.save and res["status"] == "ok":
            eng.save_checkpoint(args.save)
            res["saved_ckpt_bytes"] = os.path.getsize(args.save)
        if res["status"] == "ok" and args.B * args.T == 4096:
            ev_end = [float(eng.eval_loss(np.asarray(tok[k * 4096:(k + 1) * 4096], dtype=np.int32))) for k in range(32)]
            res["final_eval32_loss"] = float(np.mean(ev_end))
            print(f"[{args.name}] final eval32 loss = {res['final_eval32_loss']:.4f}", flush=True)
        eng.destroy()
    except Exception as exc:
        res["status"] = f"error: {exc}"
        print(f"[{args.name}] FAILED: {exc}", flush=True)
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        res["nvidia_smi_peak_mib"] = peak_smi
        res["nvidia_smi_delta_mib"] = peak_smi - base_smi if (peak_smi >= 0 and base_smi >= 0) else -1
        res["max_gpu_temp_c"] = max_temp
        os.makedirs(OUT_DIR, exist_ok=True)
        op = os.path.join(OUT_DIR, f"{args.name}.json")
        with open(op, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[{args.name}] saved -> {op} (status={res['status']}, peak_smi={peak_smi} MiB, delta={res['nvidia_smi_delta_mib']} MiB)", flush=True)


def run_suite(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    selected = CONFIGS
    if args.only:
        want = set(args.only.split(","))
        selected = [c for c in CONFIGS if c["name"] in want]
    for cfg in selected:
        if cfg["name"] == "6_S2_upcycle_E8_warm500":
            if not os.path.exists(CKPT_E4):
                print("[suite] missing CKPT_E4 for upcycle; skipping", flush=True)
                continue
            print("\n=== Upcycling E=4 -> E=8 checkpoint ===", flush=True)
            subprocess.run([sys.executable, os.path.join(ROOT, "jarvis_engine", "upcycle_moe.py"), CKPT_E4, CKPT_E8_UP, "--sigma-frac", "0.01", "--seed", "42"], check=True)
        print(f"\n=== Running {cfg['name']} ===", flush=True)
        cmd = [
            sys.executable, __file__, "--worker",
            "--name", cfg["name"], "--E", str(cfg["E"]), "--B", str(cfg["B"]), "--T", str(cfg["T"]),
            "--acc", str(cfg["acc"]), "--lr", str(cfg["lr"]), "--steps", str(args.steps_override or cfg["steps"]),
            "--load", cfg["load"], "--save", cfg["save"],
            "--lr-off", str(cfg["lr_off"]), "--data-off", str(cfg["data_off"]),
            "--warm", str(cfg["warm"]), "--decay", str(cfg["decay"]),
        ]
        subprocess.run(cmd, check=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--name", default="")
    p.add_argument("--E", type=int, default=4)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--T", type=int, default=512)
    p.add_argument("--acc", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--steps-override", type=int, default=0)
    p.add_argument("--load", default="")
    p.add_argument("--save", default="")
    p.add_argument("--lr-off", type=int, default=0)
    p.add_argument("--data-off", type=int, default=0)
    p.add_argument("--warm", type=int, default=30)
    p.add_argument("--decay", type=int, default=1000)
    p.add_argument("--only", default="")
    args = p.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
