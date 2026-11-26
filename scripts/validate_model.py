"""Opt-in real-weight GPU regression/training smoke; never run during ordinary CI."""
import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="examples/mutations.csv")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-smoke", action="store_true")
    args = parser.parse_args()
    import torch
    import numpy as np
    from unistab.loading import load_model
    from unistab.data import read_input, SequencePairDataset, experimental_targets
    from utils.pdb_utils import tied_featurize_mut
    from torch.utils.data import DataLoader
    model = load_model(args.checkpoint, "cuda:0")
    frame = read_input(args.data)
    if args.train_smoke and (not np.isfinite(experimental_targets(frame)).all()):
        parser.error("Training smoke requires complete experimental labels")
    if args.train_smoke:
        import pytorch_lightning as pl
        # Repeat a pair so every batch satisfies the regression head's BatchNorm.
        frame = frame.iloc[:2].copy()
        frame["ddG_ML"] = -experimental_targets(frame)  # Supplied MegaScale convention
        loader = DataLoader(SequencePairDataset(frame), batch_size=2, collate_fn=tied_featurize_mut)
        from pytorch_lightning.loggers import TensorBoardLogger
        trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=1,
                             limit_train_batches=1, limit_val_batches=1, num_sanity_val_steps=0,
                             logger=TensorBoardLogger(args.output, name="smoke"),
                             enable_checkpointing=False, enable_model_summary=False,
                             enable_progress_bar=False, log_every_n_steps=1)
        trainer.fit(model, loader, loader)
        print("Training/validation smoke passed (one batch each; no checkpoint written)")
        return
    # Never test numerical agreement across different batch groupings: historical
    # pooling is padding-sensitive. Each batch size gets its own legacy baseline.
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loader = DataLoader(SequencePairDataset(frame), batch_size=1, collate_fn=tied_featurize_mut)
    with torch.no_grad():
        result = [model({key: value.to(device) for key, value in batch.items()})["ddg"].cpu().tolist() for batch in loader]
    torch.cuda.synchronize()
    Path(args.output).write_text(json.dumps({"predictions": result, "seconds": time.perf_counter()-started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "torch": torch.__version__}, indent=2))


if __name__ == "__main__":
    main()
