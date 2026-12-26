"""Strict checkpoint loading without changing model parameter names."""
from pathlib import Path
import logging
import os
import torch


def select_device(device=None):
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU found. Full-model CPU inference is not validated; use a CUDA GPU.")
        device = "cuda:0"
    device = torch.device(device)
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device unavailable: {device}")
    elif device.type == "cpu":
        logging.getLogger(__name__).warning("CPU full-model inference is experimental and may fail or be very slow")
    else:
        raise ValueError("Only CUDA and experimental CPU devices are supported")
    return device


def load_model(checkpoint, device):
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"UniStab checkpoint not found: {checkpoint}")
    if os.environ.get("UNISTAB_ATTENTION_BACKEND") == "cuda":
        from openfold.utils.kernel.attention_core import attn_core_inplace_cuda
        if attn_core_inplace_cuda is None or torch.device(device).type != "cuda":
            raise RuntimeError("CUDA attention explicitly requested but the OpenFold extension/device is unavailable")
    from src.lightning_model import LightningDDGModel
    try:
        model = LightningDDGModel.load_from_checkpoint(str(checkpoint), map_location="cpu", strict=True)
    except (RuntimeError, KeyError, TypeError) as exc:
        raise RuntimeError(
            "Could not load ESMFold/UniStab weights. Use the pinned OpenFold revision and the original "
            "checkpoint. Missing parameters and shape mismatches are not ignored. Original error: " + str(exc)
        ) from exc
    return model.eval().to(device)
