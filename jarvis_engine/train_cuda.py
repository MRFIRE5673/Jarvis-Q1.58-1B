"""Train with the committed zero-flag Jarvis-Q1.58 native CUDA engine.

Committed architecture (hardcoded in C++/CUDA):
  - NVFP4 fwd+bwd (VEC16_UE4M3) + FP8 LM Head + fused ReLU² W2 quantizers
  - S2 state (int8_blk256 AdamW + int16_sr master weights + bf16 persistent grads)
  - Sparse Top-2 MoE + DeepSeek-V3 aux-free bias update (accum counts, gamma=0.001, WSD cooldown)
  - Unfrozen gamma_raw (log(0.95) init), norm1_w, norm2_w, lsf_vscale (wd=0.0)
  - Default recipe: B=16, T=512, E=4, accum=2, LR=6e-4, beta2=0.95, wd=0.1, warmup=3%, sched=wsd

Runtime knobs:
  JARVIS_BATCH_SIZE, JARVIS_SEQ_LEN, JARVIS_EXPERTS, JARVIS_ACCUM_STEPS,
  JARVIS_TRAIN_TOKENS, JARVIS_LR, JARVIS_FREEZE_BACKBONE,
  JARVIS_TRAIN_DATA, JARVIS_TRAIN_MASK, JARVIS_CKPT, JARVIS_THERMAL_GUARD
"""
import os, sys, time, struct, json, hashlib, warnings, subprocess, ctypes, numpy as np

_GPU_THROTTLE, _GPU_SHUTDOWN = 75.0, 80.0
_CPU_THROTTLE, _CPU_SHUTDOWN = 80.0, 85.0
_NVML_STATE = {"init": False, "fn": None, "dev": None, "step": 0}


def _init_nvml():
    if _NVML_STATE["init"]:
        return
    _NVML_STATE["init"] = True
    try:
        lib = ctypes.WinDLL("nvml.dll") if sys.platform == "win32" else ctypes.CDLL("libnvidia-ml.so.1")
        if lib.nvmlInit_v2() != 0:
            return
        dev = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)) != 0:
            return
        _NVML_STATE["lib"] = lib
        _NVML_STATE["dev"] = dev
        _NVML_STATE["temp_buf"] = ctypes.c_uint()
        _NVML_STATE["fn"] = lib.nvmlDeviceGetTemperature
    except Exception:
        pass


def _gpu_temp():
    _init_nvml()
    if _NVML_STATE["fn"] is not None:
        buf = _NVML_STATE["temp_buf"]
        if _NVML_STATE["fn"](_NVML_STATE["dev"], 0, ctypes.byref(buf)) == 0:
            return float(buf.value)
    _NVML_STATE["step"] += 1
    if _NVML_STATE["step"] % 50 != 1:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return float(out.split("\n")[0])
    except Exception:
        return None


def _cpu_temp():
    try:
        import psutil
        for key in ("coretemp", "k10temp", "cpu_thermal"):
            entries = psutil.sensors_temperatures().get(key, [])
            if entries:
                return max(e.current for e in entries)
    except Exception:
        pass
    return None


def thermal_check():
    gpu, cpu = _gpu_temp(), _cpu_temp()
    if gpu is not None:
        if gpu >= _GPU_SHUTDOWN:
            raise RuntimeError(f"[ThermalGuard] GPU {gpu:.1f}C >= {_GPU_SHUTDOWN}C — aborting.")
        if gpu >= _GPU_THROTTLE:
            print(f"[ThermalGuard] GPU {gpu:.1f}C — sleeping 15s", flush=True)
            time.sleep(15)
    if cpu is not None:
        if cpu >= _CPU_SHUTDOWN:
            raise RuntimeError(f"[ThermalGuard] CPU {cpu:.1f}C >= {_CPU_SHUTDOWN}C — aborting.")
        if cpu >= _CPU_THROTTLE:
            print(f"[ThermalGuard] CPU {cpu:.1f}C — sleeping 20s", flush=True)
            time.sleep(20)


_THERMAL_GUARD = os.environ.get("JARVIS_THERMAL_GUARD", "1").lower() in ("1", "y", "yes", "true")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from jarvis_engine.cuda_engine import eng, _ENGINE_AVAILABLE
if not _ENGINE_AVAILABLE or eng is None:
    sys.exit(
        "[train_cuda] ERROR: Native CUDA engine is not available.\n"
        "             To build: cd jarvis_engine/cuda_engine && python build_engine.py"
    )

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.abspath(os.path.join(ROOT, os.environ.get("JARVIS_TRAIN_DATA", os.path.join("data", "train_tokens.npy"))))
MASK_ENV = os.environ.get("JARVIS_TRAIN_MASK", "").strip()
MASK_PATH = os.path.abspath(os.path.join(ROOT, MASK_ENV)) if MASK_ENV else None
CKPT = os.path.abspath(os.path.join(ROOT, os.environ.get("JARVIS_CKPT", os.path.join("data", "jarvis_cuda.ckpt"))))
CKPT_META = CKPT + ".meta.json"
SAVE_CKPT = os.path.abspath(os.path.join(ROOT, os.environ.get("JARVIS_SAVE_CKPT", "").strip() or CKPT))
SAVE_CKPT_META = SAVE_CKPT + ".meta.json"

# Runtime knobs
L_LAYERS = int(os.environ.get("JARVIS_N_LAYERS", "24"))
C_MODEL = int(os.environ.get("JARVIS_D_MODEL", "1024"))
N_HEADS = int(os.environ.get("JARVIS_N_HEADS", "16"))
EXPERT_HIDDEN = int(os.environ.get("JARVIS_EXPERT_HIDDEN", "2048"))
B = int(os.environ.get("JARVIS_BATCH_SIZE", "16"))
T = int(os.environ.get("JARVIS_SEQ_LEN", "512"))
E = int(os.environ.get("JARVIS_EXPERTS", "4"))
ACC = int(os.environ.get("JARVIS_ACCUM_STEPS", "2"))
LR = float(os.environ.get("JARVIS_LR", "6e-4"))
FREEZE_BACKBONE = int(os.environ.get("JARVIS_FREEZE_BACKBONE", "0"))
CKPT_EVERY = int(os.environ.get("JARVIS_CKPT_EVERY", "500"))
LOG_EVERY = int(os.environ.get("JARVIS_LOG_EVERY", "50"))
WARMUP_PCT = float(os.environ.get("JARVIS_WARMUP_PCT", "0.03"))
SCHED_NAME = os.environ.get("JARVIS_SCHED", "wsd").strip().lower()
if SCHED_NAME not in ("wsd", "cosine"):
    raise ValueError("JARVIS_SCHED must be 'wsd' or 'cosine'")

# Committed optimizer & schedule constants
BETA1 = 0.9
BETA2 = 0.95
WD = 0.1
MIN_LR_RATIO = 0.1
SCHED_MODE = 1 if SCHED_NAME == "wsd" else 0
NO_DECAY_1D = 1

if L_LAYERS < 1 or C_MODEL < 64 or N_HEADS < 1 or EXPERT_HIDDEN < 64:
    raise ValueError("Invalid architecture dimensions")
if C_MODEL % N_HEADS != 0 or (C_MODEL // N_HEADS) != 64:
    raise ValueError("Requires C_MODEL % N_HEADS == 0 and head_dim == 64")
if B < 1 or T < 1 or E < 2 or E > 16:
    raise ValueError("JARVIS_BATCH_SIZE/SEQ_LEN must be >= 1 and JARVIS_EXPERTS in [2, 16]")
if ACC < 1:
    raise ValueError("JARVIS_ACCUM_STEPS must be >= 1")
if not np.isfinite(LR) or LR <= 0:
    raise ValueError("JARVIS_LR must be a finite positive value")
if FREEZE_BACKBONE not in (0, 1):
    raise ValueError("JARVIS_FREEZE_BACKBONE must be 0 or 1")

NT = B * T * ACC
tok = np.load(DATA, mmap_mode="r")
corpus_steps = len(tok) // NT
if corpus_steps == 0:
    raise ValueError(f"Need at least {NT} tokens, found {len(tok)}")

requested_tokens = os.environ.get("JARVIS_TRAIN_TOKENS", "").strip()
if requested_tokens:
    requested_tokens = int(requested_tokens)
    if requested_tokens <= 0:
        raise ValueError("JARVIS_TRAIN_TOKENS must be a positive integer")
    steps = requested_tokens // NT
    if steps == 0:
        raise ValueError(f"JARVIS_TRAIN_TOKENS must be at least {NT}")
else:
    steps = corpus_steps

train_tokens = steps * NT
print(f"Training data: {DATA}")
print(f"{len(tok):,} corpus tokens -> {steps:,} updates of {NT:,} tokens ({train_tokens:,} token exposures)")

target_mask = None
if MASK_PATH:
    if not os.path.exists(MASK_PATH):
        raise FileNotFoundError(f"Training target mask is missing: {MASK_PATH}")
    target_mask = np.load(MASK_PATH, mmap_mode="r")
    if target_mask.ndim != 1 or target_mask.shape != tok.shape or target_mask.dtype != np.uint8:
        raise ValueError("Training target mask must be a same-length uint8 array")
    if not np.isin(target_mask, (0, 1)).all():
        raise ValueError("Training target mask values must be 0 or 1")
    print(f"Response-only loss mask: {MASK_PATH}")


def validate_checkpoint(path):
    size = os.path.getsize(path)
    if size < 8 or (size - 4) % 4:
        raise ValueError(f"Invalid checkpoint size: {size:,} bytes")
    with open(path, "rb") as f:
        saved_step = struct.unpack("<i", f.read(4))[0]
    values = np.memmap(path, dtype="<f4", mode="r", offset=4)
    for start in range(0, values.size, 8_000_000):
        if not np.isfinite(values[start:start + 8_000_000]).all():
            raise ValueError(f"Checkpoint contains NaN/Inf (header step {saved_step}); refusing resume.")


run_mode = sys.argv[1] if len(sys.argv) > 1 else "fresh"
if run_mode not in ("fresh", "resume", "resume-data", "resume-lr", "resume-sft"):
    raise ValueError("usage: train_cuda.py [fresh|resume|resume-data|resume-lr|resume-sft]")
allow_sft = run_mode == "resume-sft"
resume_requested = run_mode in ("resume", "resume-data", "resume-lr", "resume-sft")
allow_new_data = run_mode in ("resume-data", "resume-sft")
allow_lr_change = run_mode in ("resume-lr", "resume-sft")
if allow_sft and not os.path.exists(CKPT):
    raise FileNotFoundError("resume-sft requires an existing native CUDA checkpoint")
if resume_requested and os.path.exists(CKPT):
    print("Validating checkpoint before resume...", flush=True)
    validate_checkpoint(CKPT)

WARMUP_STEPS = max(1, min(1000, int(round(WARMUP_PCT * steps))))
DECAY_STEPS = max(steps, WARMUP_STEPS + 1)
RUN_CONFIG = {
    "training_core_version": 5,
    "d_model": C_MODEL, "n_layers": L_LAYERS, "n_heads": N_HEADS,
    "expert_hidden": EXPERT_HIDDEN, "n_experts": E,
    "batch_size": B, "seq_len": T, "accum_steps": ACC,
    "learning_rate": LR, "beta2": BETA2, "weight_decay": WD,
    "warmup_pct": WARMUP_PCT, "sched": SCHED_NAME,
    "warmup_steps": WARMUP_STEPS, "decay_steps": DECAY_STEPS,
    "min_lr_ratio": MIN_LR_RATIO, "freeze_backbone": FREEZE_BACKBONE,
    "corpus_steps": corpus_steps, "steps_per_run": steps,
    "train_tokens": train_tokens, "batch_order_seed": 1,
    "masked_targets": target_mask is not None,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


DATA_SHA256 = sha256_file(DATA)
MASK_SHA256 = sha256_file(MASK_PATH) if MASK_PATH else None
LR_STEP_OFFSET = 0
if (allow_sft or allow_new_data) and os.path.exists(CKPT):
    with open(CKPT, "rb") as f:
        saved_hdr_step = struct.unpack("<i", f.read(4))[0]
    same_data = False
    if os.path.exists(CKPT_META):
        with open(CKPT_META, encoding="utf-8") as f:
            previous = json.load(f)
        if (previous.get("checkpoint_step") == saved_hdr_step
                and previous.get("data_sha256") == DATA_SHA256
                and previous.get("target_mask_sha256") == MASK_SHA256):
            same_data = True
            LR_STEP_OFFSET = previous.get("config", {}).get("lr_step_offset", 0)
    if not same_data:
        LR_STEP_OFFSET = saved_hdr_step
    RUN_CONFIG["lr_step_offset"] = LR_STEP_OFFSET


def validate_run_metadata(saved_step):
    if not os.path.exists(CKPT_META):
        warnings.warn("Legacy checkpoint has no metadata sidecar; resuming with current settings.", RuntimeWarning)
        return 0 if allow_new_data else saved_step
    with open(CKPT_META, encoding="utf-8") as f:
        metadata = json.load(f)
    if metadata.get("checkpoint_step") != saved_step:
        raise ValueError("Checkpoint and metadata sidecar mismatch; refusing resume.")
    data_changed = (metadata.get("data_sha256") != DATA_SHA256 or
                    metadata.get("target_mask_sha256") != MASK_SHA256)
    saved_config = metadata.get("config", {})
    if data_changed or saved_config != RUN_CONFIG:
        changed = {k for k in saved_config.keys() | RUN_CONFIG.keys() if saved_config.get(k) != RUN_CONFIG.get(k)}
        if allow_sft:
            allowed = {"learning_rate", "corpus_steps", "steps_per_run", "train_tokens",
                       "warmup_steps", "warmup_pct", "sched", "decay_steps",
                       "masked_targets", "lr_step_offset", "freeze_backbone"}
            if changed - allowed:
                raise ValueError(f"SFT checkpoint model settings differ: {sorted(changed - allowed)}")
            return 0
        if allow_lr_change:
            if data_changed or changed - {"learning_rate", "freeze_backbone"}:
                raise ValueError("resume-lr only permits LR/freeze_backbone change on same data.")
        elif not allow_new_data:
            raise ValueError("Checkpoint trained with different data or settings; refusing resume.")
        else:
            schedule_fields = {"corpus_steps", "steps_per_run", "train_tokens", "warmup_steps",
                               "warmup_pct", "sched", "decay_steps", "learning_rate",
                               "lr_step_offset", "freeze_backbone"}
            if changed - schedule_fields:
                raise ValueError(f"Checkpoint model/optimizer settings differ: {sorted(changed - schedule_fields)}")
            if data_changed:
                return 0
    return int(metadata.get("data_step", saved_step))


def save_run_metadata(data_step):
    with open(SAVE_CKPT, "rb") as f:
        checkpoint_step = struct.unpack("<i", f.read(4))[0]
    payload = {
        "checkpoint_step": checkpoint_step,
        "data_step": data_step,
        "data_sha256": DATA_SHA256,
        "target_mask_sha256": MASK_SHA256,
        "config": RUN_CONFIG,
    }
    temp_path = SAVE_CKPT_META + ".tmp"
    with open(temp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, SAVE_CKPT_META)


print(f"Load checkpoint: {CKPT}  |  Save checkpoint: {SAVE_CKPT}")
print(f"Config: L={L_LAYERS} C={C_MODEL} H={N_HEADS} hi={EXPERT_HIDDEN} B={B} T={T} E={E} accum={ACC} LR={LR:g} warmup={WARMUP_STEPS}({WARMUP_PCT:.1%}) sched={SCHED_NAME} offset={LR_STEP_OFFSET} freeze_backbone={FREEZE_BACKBONE}")
print(f"Committed: NVFP4+FP8_LM+ReLU2 | S2(int8_blk256+int16_sr+bf16) | {SCHED_NAME.upper()}(b2=0.95, wd=0.1)")


def init_weights(L=L_LAYERS, C=C_MODEL, E=E, hi=EXPERT_HIDDEN, Vp=50304, H=N_HEADS, std=0.02, seed=0):
    r = np.random.default_rng(seed)
    n = lambda *s: (r.standard_normal(s, dtype=np.float32) * std)
    eng.load_weight("emb", n(Vp, C))
    eng.load_weight("final_norm", np.ones(C, np.float32))
    for l in range(L):
        eng.load_weight(f"qkv.{l}", n(3 * C, C))
        eng.load_weight(f"out.{l}", n(C, C))
        eng.load_weight(f"w1.{l}", n(E * hi, C))
        eng.load_weight(f"w2.{l}", n(E * C, hi))
        eng.load_weight(f"norm1.{l}", np.ones(C, np.float32))
        eng.load_weight(f"norm2.{l}", np.ones(C, np.float32))
        # Kernel applies sigmoid(gamma_raw): log(0.95) -> 0.4872 keeps unnormalized S_t*q_t stable.
        eng.load_weight(f"gamma.{l}", np.full(H, np.log(0.95), np.float32))
        eng.load_weight(f"lsf_vscale.{l}", np.ones(1, np.float32))
        eng.load_weight(f"router.{l}", n(E, C))


eng.init(
    B, T, C_MODEL, N_HEADS, L_LAYERS, E, 2, EXPERT_HIDDEN, 50257, 50304, 64, ACC,
    LR, BETA1, BETA2, 1e-8, WD, 1.0, 0.0, 0.01, 0.1, 0.99, 0,
    WARMUP_STEPS, DECAY_STEPS, MIN_LR_RATIO, LR_STEP_OFFSET,
    SCHED_MODE, NO_DECAY_1D, FREEZE_BACKBONE,
)

resuming = resume_requested and os.path.exists(CKPT)
data_start_step = 0
if resuming:
    with open(CKPT, "rb") as f:
        start_step = struct.unpack("<i", f.read(4))[0]
    data_start_step = validate_run_metadata(start_step)
    eng.load_checkpoint(CKPT)
    print("resumed")
else:
    init_weights()

if data_start_step > steps:
    raise ValueError(f"Checkpoint data step {data_start_step} exceeds this run's {steps} steps")
if data_start_step == steps:
    print(f"Training already complete: {steps}/{steps} steps; checkpoint unchanged.")
    sys.exit(0)

t0, ema = time.time(), None
first_epoch, first_offset = divmod(data_start_step, corpus_steps)
last_epoch = (steps - 1) // corpus_steps
for epoch in range(first_epoch, last_epoch + 1):
    order = np.random.default_rng(1 + epoch).permutation(corpus_steps)
    start_offset = first_offset if epoch == first_epoch else 0
    end_offset = min(corpus_steps, steps - epoch * corpus_steps)
    for offset in range(start_offset, end_offset):
        i = epoch * corpus_steps + offset
        start = order[offset] * NT
        batch = np.asarray(tok[start:start + NT], dtype=np.int32)
        if target_mask is None:
            loss = eng.train_step(batch)
        else:
            batch_mask = target_mask[start:start + NT]
            active_targets = int(np.count_nonzero(batch_mask.reshape(B * ACC, T)[:, 1:]))
            if active_targets == 0:
                raise ValueError(f"No assistant targets in training batch {i}")
            loss = eng.train_step_masked(batch, batch_mask, active_targets)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {i}; aborting without saving.")
        if _THERMAL_GUARD:
            thermal_check()
        ema = loss if ema is None else 0.98 * ema + 0.02 * loss

        if i % LOG_EVERY == 0:
            el = time.time() - t0
            run_tokens = (i - data_start_step + 1) * NT
            mi = eng.memory_info()
            gp = _gpu_temp()
            t_str = f"{gp:.0f}C" if gp is not None else "n/a"
            print(
                f"step {i:>6}/{steps}  loss {loss:.4f}  ema {ema:.4f}  "
                f"{run_tokens / max(el, 1e-9):,.0f} tok/s  temp {t_str}  "
                f"vram {mi['used_mb']}MiB",
                flush=True,
            )

        if i and CKPT_EVERY > 0 and i % CKPT_EVERY == 0:
            eng.save_checkpoint(SAVE_CKPT)
            save_run_metadata(i + 1)
            print(f"  [checkpoint step {i}] ema loss {ema:.4f}", flush=True)

eng.save_checkpoint(SAVE_CKPT)
save_run_metadata(steps)
print(f"done. final ema loss {ema:.4f} -> {SAVE_CKPT}")
