"""Explicit device selection for the independent portable development copy."""

from __future__ import annotations

from contextlib import contextmanager
import os

import torch


PORTABLE_EXECUTION_ID = "PORTABLE_DEVICE_DEVELOPMENT_V1"


def resolve_torch_device(device_arg="auto", gpu_arg="0") -> torch.device:
    requested = str(device_arg or "auto").strip().lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        requested = "cuda"
    if requested == "cuda":
        requested = f"cuda:{gpu_arg}"
    if not requested.startswith("cuda:"):
        raise ValueError("device must be auto, cpu, cuda, or cuda:<id>")
    try:
        index = int(requested.split(":", 1)[1])
    except ValueError as exc:
        raise ValueError("CUDA index must be a nonnegative integer") from exc
    if index < 0:
        raise ValueError("CUDA index must be a nonnegative integer")
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{requested} requested but CUDA is unavailable; select cpu or install "
            "a CUDA-enabled PyTorch build on a compatible GPU host. No silent fallback."
        )
    if index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA index {index} exceeds visible device count")
    return torch.device(f"cuda:{index}")


@contextmanager
def fork_device_rng(device):
    """Isolate auxiliary sampling on CPU and the selected CUDA generator."""
    selected = torch.device(device)
    devices = []
    if selected.type == "cuda":
        devices = [selected.index if selected.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        yield


def require_compatible_device(device, *, portable=False, context="runtime"):
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError(f"{context} supports CPU or CUDA only")
    if selected.type != "cpu" and not portable:
        raise ValueError(f"{context} is restricted to CPU outside portable development")


def validate_portable_scope(args):
    if not getattr(args, "portable_device_runtime", False):
        return
    for name in (
        "safe_rl_formal_protocol_id", "safe_rl_goal04a_protocol_id",
        "safe_rl_goal04b_protocol_id", "safe_rl_goal04c_protocol_id",
        "safe_rl_goal04e_protocol_id",
    ):
        if getattr(args, name, ""):
            raise ValueError(f"portable development cannot reuse frozen execution scope: {name}")
    phase = getattr(args, "safe_rl_episode_r2_phase", "")
    if phase not in {"", "engineering_pilot"}:
        raise ValueError("portable development cannot execute frozen R2 calibration/confirmation")


def device_metadata(device):
    selected = torch.device(device)
    return {
        "execution_identity": PORTABLE_EXECUTION_ID,
        "execution_device": str(selected),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
        "formal_evidence": False,
    }
