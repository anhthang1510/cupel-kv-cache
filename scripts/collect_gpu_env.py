#!/usr/bin/env python3
"""
Cupel (VeriKV) v21 — Hardware, Driver, Python & Git Provenance Collector
Saves `results/env_info.json` and `results/env_info.txt` for artifact reproducibility.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=5).strip()
    except Exception:
        return "unavailable"


def collect_env_info(output_dir: Path = ROOT / "results") -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "python_version": sys.version.split()[0],
        "git_commit": _run_cmd(["git", "rev-parse", "HEAD"]),
        "packages": {},
        "cuda_available": False,
        "gpu_name": None,
        "nvidia_smi": _run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]) if shutil.which("nvidia-smi") else "no_nvidia_smi",
        "nvcc_version": _run_cmd(["nvcc", "--version"]) if shutil.which("nvcc") else "no_nvcc",
        "java_version": _run_cmd(["java", "-version"]) if shutil.which("java") else "no_java",
    }
    for pkg in ("numpy", "scipy", "matplotlib", "yaml", "torch", "transformers", "vllm", "triton"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info["packages"][pkg] = "not_installed"

    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["torch_cuda_version"] = torch.version.cuda
    except ImportError:
        pass

    (output_dir / "env_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    txt_lines = [
        f"Cupel v21 Environment Snapshot ({info['captured_utc']})",
        f"OS             : {info['os']} ({info['machine']}, {info['cpu_count_logical']} CPUs)",
        f"Python         : {info['python_version']}",
        f"Git Commit     : {info['git_commit']}",
        f"CUDA Available : {info['cuda_available']} (GPU: {info['gpu_name']})",
        f"nvidia-smi     : {info['nvidia_smi']}",
        f"Packages       : {json.dumps(info['packages'])}",
    ]
    (output_dir / "env_info.txt").write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return info


if __name__ == "__main__":
    res = collect_env_info()
    print(f"[Env Info] Saved results/env_info.json (Python {res['python_version']}, CUDA={res['cuda_available']}, PyTorch={res['packages'].get('torch')})")
