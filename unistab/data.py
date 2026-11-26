"""Validated sequence-pair inputs without requiring experimental labels."""
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

AMINO_ACIDS = frozenset("ARNDCQEGHILKMFPSTWYVX")


def read_input(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    # Preserve identifiers, leading zeros, and literal "NA" sequences/metadata.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"wt_seq", "mut_seq"} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("Input CSV contains no samples")
    if "predicted_ddg" in frame.columns:
        raise ValueError("Input already contains reserved output column predicted_ddg")
    for column in ("wt_seq", "mut_seq"):
        for index, seq in enumerate(frame[column]):
            if not isinstance(seq, str) or not seq:
                raise ValueError(f"CSV row {index + 2}, {column}: empty sequence")
            invalid = set(seq) - AMINO_ACIDS
            if invalid:
                raise ValueError(f"CSV row {index + 2}, {column}: invalid residues {sorted(invalid)}; use uppercase amino acids or X")
    if "ddG_ML" in frame:
        labels = pd.to_numeric(frame["ddG_ML"], errors="coerce")
        present = frame["ddG_ML"].str.strip().ne("")
        bad = present & (~np.isfinite(labels))
        if bad.any():
            raise ValueError(f"CSV row {np.flatnonzero(bad)[0] + 2}: ddG_ML must be finite or blank")
    return frame


def experimental_targets(frame):
    if "ddG_ML" not in frame:
        return np.full(len(frame), np.nan)
    return pd.to_numeric(frame["ddG_ML"], errors="coerce").to_numpy(dtype=float)


class SequencePairDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        label = row.get("ddG_ML", float("nan"))
        if isinstance(label, str) and not label.strip():
            label = float("nan")
        return {"wt_seq": row.wt_seq, "mut_seq": row.mut_seq,
                "WT_name": row.get("WT_name", str(index)),
                "ddG": float(label)}
