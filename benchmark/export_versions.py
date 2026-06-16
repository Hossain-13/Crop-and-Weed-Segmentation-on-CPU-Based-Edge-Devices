"""Export package versions and system information to versions.txt."""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.logging_utils import append_history
from utils.system_info import collect_system_info


def run_command(cmd: list[str]) -> str:
    """Run a command and return stdout/stderr without raising."""
    try:
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
        text = (result.stdout or result.stderr or "").strip()
        return text
    except Exception as exc:
        return f"unavailable: {exc}"


def version_of(module_name: str, dist_name: str | None = None) -> str:
    """Return an installed package version or a readable missing marker."""
    try:
        return metadata.version(dist_name or module_name)
    except metadata.PackageNotFoundError:
        pass

    try:
        module = importlib.import_module(module_name)
        return str(getattr(module, "__version__", "installed_unknown_version"))
    except Exception as exc:
        return f"not installed ({exc.__class__.__name__})"


def get_git_info() -> dict[str, str]:
    dirty = run_command(["git", "status", "--porcelain"])
    return {
        "git_commit": run_command(["git", "rev-parse", "HEAD"]),
        "git_branch": run_command(["git", "branch", "--show-current"]),
        "git_dirty": dirty if dirty else "clean",
    }


def cuda_lines() -> list[str]:
    lines = [
        "CUDA",
        "----",
        f"CUDA available: {torch.cuda.is_available()}",
        f"torch.version.cuda: {getattr(torch.version, 'cuda', None)}",
        f"cuDNN available: {torch.backends.cudnn.is_available()}",
        f"cuDNN version: {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'unavailable'}",
    ]

    if torch.cuda.is_available():
        lines.append(f"CUDA device count: {torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            lines.append(f"CUDA device {idx}: {torch.cuda.get_device_name(idx)}")
            lines.append(f"CUDA device {idx} total_memory_GB: {props.total_memory / (1024**3):.2f}")
            if hasattr(torch.cuda, "is_bf16_supported"):
                lines.append(f"CUDA bfloat16 supported: {torch.cuda.is_bf16_supported()}")
    return lines


def directml_lines() -> list[str]:
    lines = ["DirectML", "--------"]
    try:
        import torch_directml

        lines.append(f"torch-directml: {getattr(torch_directml, '__version__', 'installed')}")
        try:
            device = torch_directml.device()
            lines.append(f"DirectML device: {device}")
            lines.append("DirectML available: true")
        except Exception as exc:
            lines.append(f"DirectML import OK but device failed: {exc}")
            lines.append("DirectML available: false")
    except Exception as exc:
        lines.append(f"DirectML available: false ({exc.__class__.__name__})")
    return lines


def main() -> None:
    out = PROJECT_ROOT / "versions.txt"

    try:
        pip_version = subprocess.check_output([sys.executable, "-m", "pip", "--version"], text=True).strip()
    except Exception as exc:
        pip_version = f"pip version failed: {exc}"

    try:
        pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    except Exception as exc:
        pip_freeze = f"pip freeze failed: {exc}"

    info = collect_system_info()
    git_info = get_git_info()

    packages = [
        ("PyTorch", "torch", "torch"),
        ("torchvision", "torchvision", "torchvision"),
        ("torch-directml", "torch_directml", "torch-directml"),
        ("numpy", "numpy", "numpy"),
        ("pandas", "pandas", "pandas"),
        ("opencv-python", "cv2", "opencv-python"),
        ("pillow", "PIL", "pillow"),
        ("albumentations", "albumentations", "albumentations"),
        ("segmentation-models-pytorch", "segmentation_models_pytorch", "segmentation-models-pytorch"),
        ("timm", "timm", "timm"),
        ("transformers", "transformers", "transformers"),
        ("thop", "thop", "thop"),
        ("fvcore", "fvcore", "fvcore"),
        ("scipy", "scipy", "scipy"),
        ("scikit-image", "skimage", "scikit-image"),
        ("yacs", "yacs", "yacs"),
        ("tifffile", "tifffile", "tifffile"),
        ("matplotlib", "matplotlib", "matplotlib"),
        ("psutil", "psutil", "psutil"),
        ("rasterio", "rasterio", "rasterio"),
    ]

    lines: list[str] = [
        f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"OS: {platform.platform()}",
        f"Platform machine: {platform.machine()}",
        f"Platform processor: {platform.processor()}",
        f"Python: {sys.version.replace(chr(10), ' ')}",
        f"Python executable: {sys.executable}",
        f"Conda env: {os.environ.get('CONDA_DEFAULT_ENV', 'unknown')}",
        f"pip: {pip_version}",
        f"CPU model: {info.get('cpu_model', 'unknown')}",
        f"CPU count: {info.get('cpu_count', 'unknown')}",
        f"RAM GB: {info.get('ram_gb', 'unknown')}",
        f"Platform details: {info.get('platform_details', 'unknown')}",
        "",
        *cuda_lines(),
        "",
        *directml_lines(),
        "",
        "Important packages",
        "------------------",
    ]

    for label, import_name, dist_name in packages:
        lines.append(f"{label}: {version_of(import_name, dist_name)}")

    lines.extend(
        [
            "",
            "Git",
            "---",
            f"git_commit: {git_info['git_commit']}",
            f"git_branch: {git_info['git_branch']}",
            f"git_dirty: {git_info['git_dirty']}",
            "",
            "pip freeze:",
            pip_freeze,
        ]
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    append_history(f"export_versions.py wrote {out}")
    print(f"Version information written to {out}")


if __name__ == "__main__":
    main()
