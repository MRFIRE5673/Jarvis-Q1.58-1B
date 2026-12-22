# S2 Winner: `int8_blk256` Optimizer + `int16_sr` Master Weights + `NVFP4` Fwd/Bwd

Validated in controlled 1,000-step A/B testing (`ab_runs/vram_formats`, now cleaned) on **RTX 5070 (SM120a)**, `B=8, T=512, accum=2` (`8,192 tok/step`), `100M` English FineWeb-Edu slice (`seed=0`, `LR=2e-5, WD=0.01`).

## Exact Flags
```bat
set JARVIS_NVFP4=1
set JARVIS_NVFP4_BWD=1
set JARVIS_OPT_FMT=int8_blk256
set JARVIS_WEIGHT_FMT=int16_sr
set JARVIS_GRAD_FMT=bf16
```

## Measured Results vs FP32/BF16 Baseline
| Metric | Baseline (`fp32 / fp32 / bf16`) | S2 Winner (`int8_blk256 / int16_sr / bf16`) | Delta |
| :--- | :---: | :---: | :---: |
| **Bytes/Param (Opt+W+Grad)** | `14.000` | `6.031` | `-7.969` |
| **Peak VRAM (`nvidia-smi` MiB)** | `11,509` (`+10,405`) | **`7,359`** (`+6,252`) | **`-4,153 MiB`** |
| **Steady Throughput (`tok/s`)** | `36,895` | **`40,028`** | **`+8.5%`** |
| **EMA1000 Loss** | `6.9467` | **`6.9327`** | **`-0.0140`** |
| **Ternary `{-1, 0, +1}` Ratio** | `34.5 / 31.0 / 34.5` | `34.5 / 31.0 / 34.5` | `0.0` |
| **NaN / Inf Events** | `0` | `0` | — |

## Archived Files
- `vram_formats.h`, `vram_formats.cu`, `vram_codebooks.h` — exact CUDA implementation (Philox-4x32-10 SR, `bitsandbytes` dynamic-exponent 8-bit codebooks, `int16_t` fixed-point `[-1.5, 1.5]` master weights).
- `S2_int8_int16sr.json`, `baseline_fp32_bf16.json` — raw 1,000-step A/B result logs.
