# setup.py — Jarvis-Q1.58-500M Native CUDA Engine Build Script
# =============================================================================
# Target: NVIDIA GeForce RTX 5070 (GB205, SM120, Blackwell)
#
# VERIFIED HARDWARE FACTS:
#   Compute capability: 12.0 (sm_120)
#   CUDA 12.8+ required for native sm_120 kernel support
#   Compilation flag: -gencode=arch=compute_120,code=sm_120
#   SM120 uses TMA (like Hopper sm_90), NOT TMEM/tcgen05 (datacenter sm_100 only)
#
# IMPORTANT NOTE ON CUDA TOOLKIT VERSION:
#   memory.md specifies CUDA 13.3 (may be a lab-internal nightly or future release).
#   The standard public release as of 2025 is CUDA 12.8 for sm_120 support.
#   This script accepts both CUDA 12.8+ and CUDA 13.x.
#
# Build:
#   cd jarvis_engine/cuda_engine
#   python setup.py build_ext --inplace
#   copy native_cuda_engine*.pyd ..\..
#
# Quick dev build:
#   python setup.py build_ext --inplace --verbose
# =============================================================================

import os
import sys
import glob
import shutil
import subprocess
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch.utils.cpp_extension as cpp_ext

# =============================================================================
# 1. MSVC ENVIRONMENT (Windows only)
# =============================================================================
if sys.platform == "win32" and not shutil.which("cl"):
    vs_roots = [
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\Community",
    ]
    for root in vs_roots:
        bat = os.path.join(root, "VC", "Auxiliary", "Build", "vcvars64.bat")
        if os.path.exists(bat):
            print(f"[setup.py] Initializing MSVC via: {bat}")
            out = subprocess.check_output(f'"{bat}" && set', shell=True, text=True,
                                          stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                if "=" in line:
                    k, _, v = line.partition("=")
                    os.environ[k.strip()] = v.strip()
            os.environ["DISTUTILS_USE_SDK"] = "1"
            print(f"  cl.exe found: {shutil.which('cl')}")
            break

if sys.platform == "win32" and not shutil.which("cl"):
    print("[setup.py] WARNING: MSVC cl.exe not found. Build may fail.")

# =============================================================================
# 2. CUDA_HOME AUTO-DETECTION
# =============================================================================
cuda_home = (os.environ.get("CUDA_HOME") or
             os.environ.get("CUDA_PATH") or
             os.environ.get("CUDA_ROOT"))

if not cuda_home:
    patterns = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*",
        "/usr/local/cuda-*",
        "/usr/local/cuda",
    ]
    for pat in patterns:
        found = sorted(glob.glob(pat), reverse=True)
        if found:
            cuda_home = found[0]
            break

if cuda_home:
    os.environ.setdefault("CUDA_HOME", cuda_home)
    os.environ.setdefault("CUDA_PATH", cuda_home)
    cuda_bin = os.path.join(cuda_home, "bin")
    if cuda_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = cuda_bin + os.pathsep + os.environ.get("PATH", "")
    cuda_inc = os.path.join(cuda_home, "include")
    if sys.platform == "win32":
        cuda_lib = os.path.join(cuda_home, "lib", "x64")
    else:
        cuda_lib = os.path.join(cuda_home, "lib64")
        if not os.path.exists(cuda_lib):
            cuda_lib = os.path.join(cuda_home, "lib")
    print(f"[setup.py] CUDA_HOME: {cuda_home}")
else:
    cuda_inc = ""
    cuda_lib = ""
    print("[setup.py] WARNING: CUDA_HOME not found. Build may fail.")

# CUDA minor-version mismatches can work, but they must be an explicit choice.
# The default keeps PyTorch's compatibility check intact.
if os.environ.get("JARVIS_ALLOW_CUDA_MISMATCH") == "1":
    _check_cuda_version = getattr(cpp_ext, "_check_cuda_version", None)
    if _check_cuda_version:
        def _allow_cuda_mismatch(*args, **kwargs):
            try:
                _check_cuda_version(*args, **kwargs)
            except RuntimeError as exc:
                print(f"[setup.py] CUDA mismatch explicitly allowed: {exc}")
        cpp_ext._check_cuda_version = _allow_cuda_mismatch

# =============================================================================
# 3. NVCC FLAGS — SM120 Blackwell exclusive
# No fallback fatbins (sm_80, sm_90, etc.) — 100% native SM120 ISA.
# =============================================================================
# Architecture detection: Auto-detect connected GPU or allow manual override
target_archs = []
env_arch = os.environ.get("JARVIS_CUDA_ARCH") or os.environ.get("TORCH_CUDA_ARCH_LIST")
if env_arch:
    for arch in env_arch.replace(";", " ").split():
        arch_clean = arch.strip().replace(".", "")
        if arch_clean:
            garch = "120a" if arch_clean == "120" else arch_clean
            target_archs.append(f"-gencode=arch=compute_{garch},code=sm_{garch}")
elif torch.cuda.is_available():
    try:
        cap = torch.cuda.get_device_capability()
        arch_code = f"{cap[0]}{cap[1]}"
        garch = "120a" if arch_code == "120" else arch_code
        target_archs.append(f"-gencode=arch=compute_{garch},code=sm_{garch}")
        print(f"[setup.py] Auto-detected GPU architecture: sm_{garch}")
    except Exception:
        pass

if not target_archs:
    # Default to SM120 (Blackwell RTX 5070) with common fallback archs
    target_archs = [
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=sm_90",
        "-gencode=arch=compute_120,code=sm_120",
    ]

nvcc_flags = target_archs + [
    # Optimization
    "-O3",
    "--use_fast_math",

    # C++ standard
    "-std=c++20",

    # MSVC-compatible preprocessor (required for CCCL headers on Windows)
    "-Xcompiler", "/Zc:preprocessor" if sys.platform == "win32" else "-Xcompiler,-Wno-deprecated-declarations",

    # Allow constexpr in device code
    "--expt-relaxed-constexpr",

    # Line info for Nsight Compute profiling
    "--generate-line-info",

    # Show register/smem usage per kernel (useful for occupancy analysis)
    "--ptxas-options=-v",

    # Warn on potential performance issues
    "--ptxas-options=-warn-lmem-usage",

    # Suppress CCCL traditional preprocessor warning
    "-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING",
]

# =============================================================================
# 5. MSVC / GCC FLAGS FOR C++ SOURCES (.cpp)
# =============================================================================
if sys.platform == "win32":
    cxx_flags = [
        "/O2",
        "/std:c++20",
        "/Zc:preprocessor",
        "/EHsc",
        "/wd4819",
        "/wd4251",
    ]
    link_flags = []
else:
    cxx_flags  = ["-O3", "-std=c++20", "-Wno-deprecated-declarations"]
    link_flags = []

extra_compile_args = {
    "cxx":  cxx_flags,
    "nvcc": nvcc_flags,
}

# =============================================================================
# 6. INCLUDE / LIBRARY PATHS
# cublas64_12 (from PyTorch) works for BF16 cublasGemmEx on SM120.
# cublasLt64_13 (from CUDA 13.3) needed for grouped layout API (new in 13.x).
# =============================================================================
include_dirs = []
library_dirs = []

import torch as _torch
_torch_lib = os.path.join(os.path.dirname(_torch.__file__), "lib")

if os.path.exists(os.path.join(cuda_lib, "cublas.lib")) and os.path.exists(os.path.join(cuda_lib, "cublasLt.lib")):
    # Prefer matching CUDA toolkit libraries (e.g., CUDA 13.3 cublas64_13 / cublasLt64_13)
    # over PyTorch's older bundled cublas64_12 to avoid mixed-version runtime issues on SM120.
    libraries = ["cublas", "cublasLt"]
elif os.path.exists(os.path.join(_torch_lib, "cublas64_12.lib")):
    library_dirs.insert(0, _torch_lib)
    libraries = ["cublas64_12", "cublasLt"]
else:
    libraries = ["cublas", "cublasLt"]

if cuda_inc and os.path.exists(cuda_inc):
    include_dirs.append(cuda_inc)
if cuda_lib and os.path.exists(cuda_lib):
    library_dirs.insert(0, cuda_lib)

# =============================================================================
# 7. SOURCE FILES
# =============================================================================
sources = [
    "bindings.cpp",        # Python bindings
    "cuda_engine.cpp",     # Memory allocation (no kernels)
    "runtime.cu",          # Stream, graph, L2 persistence
    "cublaslt_engine.cu",  # cuBLASLt GEMM orchestration
    "attention.cu",        # ELU+RoPE, Associative Linear Attention
    "moe.cu",              # Top-2 gating, dispatch, expert, scatter
    "liquid_state_fusion.cu",# LSF SNN membrane dynamics
    "ternary.cu",          # Q1.58 ternary quantization + STE
    "cuda_engine_kernels.cu",# RMSNorm, XEnt, embedding, residual add
    "optimizer.cu",        # Fused vec4 AdamW
    "vram_formats.cu",     # S2 default (int8_blk256 + int16_sr) & low-bit format toggles
    "backward.cu",         # Grad accumulation, router backward
    "core_kernels.cu",     # RMSNorm fwd/bwd, linear attn fwd/bwd, MoE combine
    "full_engine.cu",      # 24-layer orchestration + CUDA Graph
    "decode.cu",           # Native single-token decode & autoregressive generation
]

# =============================================================================
# 8. BUILD
# =============================================================================
print(f"[setup.py] Building native_cuda_engine for SM120 (RTX 5070 Blackwell)")
print(f"  PyTorch {torch.__version__} | CUDA {torch.version.cuda}")

setup(
    name="native_cuda_engine",
    version="1.0.0",
    description="Jarvis-Q1.58-500M Native CUDA Training Engine (RTX 5070 / SM120)",
    author="Jarvis Project",
    ext_modules=[
        CUDAExtension(
            name="native_cuda_engine",
            sources=sources,
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            libraries=libraries,
            extra_compile_args=extra_compile_args,
            extra_link_args=link_flags,
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    zip_safe=False,
)
