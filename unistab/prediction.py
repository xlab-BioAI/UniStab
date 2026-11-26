"""Prediction orchestration with row-preserving outputs."""
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SequencePairDataset, read_input, experimental_targets
from .evaluation import evaluate
from .loading import load_model, select_device


def run_inference(checkpoint_path, csv_path, output_dir, dataset_name="Test",
                  batch_size=1, device=None, num_workers=0, backend="auto",
                  label_sign="negative-stabilizing"):
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers must be nonnegative")
    if backend not in {"auto", "torch", "cuda"}:
        raise ValueError("backend must be auto, torch, or cuda")
    if label_sign not in {"negative-stabilizing", "positive-stabilizing"}:
        raise ValueError("Unknown label sign convention")
    if not dataset_name or Path(dataset_name).name != dataset_name or dataset_name in {".", ".."}:
        raise ValueError("name must be a filename, without directory components")
    frame = read_input(csv_path)
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"UniStab checkpoint not found: {checkpoint_path}")
    os.environ["UNISTAB_ATTENTION_BACKEND"] = backend
    from openfold.utils.kernel.unistab_attention import _REPORTED
    _REPORTED.clear()
    started = time.perf_counter()
    device = select_device(device)
    if device.type == "cuda":
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    model = load_model(checkpoint_path, device)
    from utils.pdb_utils import tied_featurize_mut
    loader = DataLoader(SequencePairDataset(frame), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers, collate_fn=tied_featurize_mut)
    predictions = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            try:
                batch = {key: value.to(device) for key, value in batch.items()}
                pred = model(batch)["ddg"].detach().cpu().reshape(-1)
                if len(pred) != len(batch["wt_tokens"]) or not torch.isfinite(pred).all():
                    raise ValueError("Model returned invalid or incomplete predictions")
                predictions.append(pred.numpy())
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"Prediction failed at batch {index + 1} (CSV row {index * batch_size + 2}); no results written: {exc}") from exc
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    predictions = np.concatenate(predictions)
    targets = experimental_targets(frame)
    if label_sign == "positive-stabilizing":
        targets = -targets
    metrics = evaluate(predictions, targets)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame.assign(predicted_ddg=predictions).to_csv(output / f"{dataset_name}_predictions.csv", index=False)
    (output / f"{dataset_name}_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    np.savez(output / f"{dataset_name}_results.npz", predictions=predictions, targets=targets, fusion_metrics=metrics)
    (output / "checkpoint.txt").write_text(str(Path(checkpoint_path).resolve()) + "\n")
    (output / f"{dataset_name}_run.json").write_text(json.dumps({"checkpoint": str(Path(checkpoint_path).resolve()),
        "device": str(device), "requested_backend": backend, "torch": torch.__version__,
        "label_sign": label_sign, "batch_size": batch_size,
        "observed_attention_backends": sorted({backend for backend, reason in _REPORTED}),
        "elapsed_seconds_including_load": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}, indent=2) + "\n")
    logging.getLogger(__name__).info("Saved %d predictions to %s", len(frame), output)
    return {"predictions": predictions, "targets": targets, "fusion_metrics": metrics}
