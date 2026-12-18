"""
check_deps.py  -  checks every library the STT project needs and installs the missing ones.

Usage:
    python check_deps.py                 # check, then ask before installing
    python check_deps.py --yes           # install missing libraries without asking
    python check_deps.py --optional      # also check/install optional libs (speaker filter)
    python check_deps.py --check-only    # only report, never install
"""

import argparse
import ctypes.util
import importlib.util
import shutil
import subprocess
import sys
from importlib import metadata

# ------------------------------------------------------------------ settings
TORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu121"   # change to match your driver
SUPPORTED_PYTHON = [(3, 10), (3, 11), (3, 12)]

# (import name, pip package, what it is used for, required?)
# ORDER MATTERS: torch must be installed before NeMo.
PACKAGES = [
    ("packaging",   "packaging",         "Version parsing; needed while NeMo builds",              True),
    ("Cython",      "Cython",            "Needed to build some NeMo dependencies",                 True),
    ("numpy",       "numpy",             "Audio arrays, volume (RMS) maths, concatenating blocks", True),
    ("scipy",       "scipy",             "Band-pass filter (100 Hz high-pass + low-pass)",         True),
    ("requests",    "requests",          "POSTs status / partial / final text to the orchestrator", True),
    ("sounddevice", "sounddevice",       "Microphone input (and enrollment recording)",            True),
    ("torch",       "torch",             "Deep-learning engine that runs Parakeet (GPU or CPU)",   True),
    ("torchaudio",  "torchaudio",        "Audio helpers used by NeMo",                             True),
    ("nemo",        "nemo_toolkit[asr]", "NVIDIA NeMo: loads and runs the Parakeet model "
                                         "(also pulls in hydra-core, omegaconf, lightning)",      True),
    ("resemblyzer", "resemblyzer",       "Speaker verification: only the interviewee's voice",     False),
]

# Python standard-library modules the project uses (nothing to install)
STDLIB_USED = {
    "atexit": "stop the mic even if the program crashes",
    "collections": "deque buffers for pre-roll and barge-in",
    "logging": "silence NeMo's noisy logs",
    "os": "environment settings, temp files",
    "queue": "pass audio blocks from the mic thread to the worker",
    "signal": "clean shutdown on SIGTERM",
    "tempfile": "temp wav fallback for older NeMo",
    "threading": "worker, heartbeat, partial-text threads and locks",
    "time": "timers and timestamps",
    "wave": "save last_answer.wav for debugging",
}


# ------------------------------------------------------------------ helpers
def is_installed(import_name):
    try:
        return importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        return False


def version_of(pip_name):
    base = pip_name.split("[")[0]
    try:
        return metadata.version(base)
    except metadata.PackageNotFoundError:
        return "?"


def has_nvidia_gpu():
    return shutil.which("nvidia-smi") is not None


def pip_install(args):
    cmd = [sys.executable, "-m", "pip", "install", *args]
    print("   $", " ".join(cmd))
    return subprocess.call(cmd) == 0


def install_package(pip_name):
    if pip_name in ("torch", "torchaudio"):
        if has_nvidia_gpu():
            print(f"   NVIDIA GPU detected -> installing CUDA build of {pip_name}")
            return pip_install([pip_name, "--index-url", TORCH_CUDA_INDEX])
        print(f"   No NVIDIA GPU detected -> installing CPU build of {pip_name}")
    return pip_install([pip_name])


def check_python():
    v = sys.version_info
    ok = (v.major, v.minor) in SUPPORTED_PYTHON
    label = f"{v.major}.{v.minor}.{v.micro}"
    if ok:
        print(f"[ok]      Python {label}")
    else:
        wanted = ", ".join(f"{a}.{b}" for a, b in SUPPORTED_PYTHON)
        print(f"[WARNING] Python {label} - NeMo works best on {wanted}. "
              "Installation may fail on other versions.")
    return ok


def check_system_libs():
    """Only reports. System packages need sudo, so we never install them for you."""
    if not sys.platform.startswith("linux"):
        return
    print("\nSystem libraries (Linux / WSL2):")
    missing = []
    if not shutil.which("ffmpeg"):
        missing.append("ffmpeg")
    if not ctypes.util.find_library("sndfile"):
        missing.append("libsndfile1")
    if not ctypes.util.find_library("portaudio"):
        missing.append("libportaudio2")
    if missing:
        print(f"[missing] {', '.join(missing)}")
        print(f"          run: sudo apt install -y {' '.join(missing)} build-essential")
    else:
        print("[ok]      ffmpeg, libsndfile, portaudio found")


def verify_final():
    print("\nFinal check (importing the libraries for real)...")
    ok = True
    for stmt in ("import numpy", "import scipy.signal", "import requests",
                 "import sounddevice", "import torch",
                 "import nemo.collections.asr"):
        r = subprocess.run([sys.executable, "-c", stmt],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[ok]      {stmt}")
        else:
            ok = False
            last = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "unknown error"
            print(f"[FAILED]  {stmt}  ->  {last}")
    try:
        import torch
        print(f"\nGPU available to PyTorch: {torch.cuda.is_available()}")
        if has_nvidia_gpu() and not torch.cuda.is_available():
            print("[WARNING] An NVIDIA GPU exists but torch is the CPU build. "
                  "Run: pip uninstall -y torch torchaudio, then run this script again.")
    except Exception:
        pass
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="install without asking")
    ap.add_argument("--optional", action="store_true", help="include optional libraries")
    ap.add_argument("--check-only", action="store_true", help="never install")
    args = ap.parse_args()

    print("=== STT project dependency check ===\n")
    check_python()

    print("\nThird-party libraries:")
    missing = []
    for import_name, pip_name, purpose, required in PACKAGES:
        if not required and not args.optional:
            print(f"[skipped] {pip_name:<20} optional - {purpose}")
            continue
        if is_installed(import_name):
            print(f"[ok]      {pip_name:<20} {version_of(pip_name):<10} {purpose}")
        else:
            tag = "missing" if required else "missing*"
            print(f"[{tag}] {pip_name:<20} {'':<10} {purpose}")
            missing.append((import_name, pip_name))

    print("\nStandard library (built in, nothing to install):")
    for name, purpose in STDLIB_USED.items():
        print(f"[ok]      {name:<12} {purpose}")

    check_system_libs()

    if not missing:
        print("\nAll libraries are installed.")
        verify_final()
        return

    print(f"\n{len(missing)} library(ies) missing: "
          f"{', '.join(p for _, p in missing)}")
    if args.check_only:
        return
    if not args.yes:
        if input("Install them now? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing installed.")
            return

    pip_install(["--upgrade", "pip"])
    failed = []
    for import_name, pip_name in missing:
        print(f"\nInstalling {pip_name} ...")
        if not install_package(pip_name):
            failed.append(pip_name)

    if failed:
        print(f"\nFailed to install: {', '.join(failed)}")
        print("Read the error above. Common fixes: use Python 3.10-3.12, "
              "install build tools, or run inside WSL2/Linux for NeMo.")
    verify_final()


if __name__ == "__main__":
    main()