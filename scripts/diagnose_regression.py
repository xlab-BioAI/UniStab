"""Capture intermediate activations to localize cross-environment drift.

Run against the original checkout and current installed package separately, with
identical published weights and a labeled CSV. No checkpoint is modified.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from src.lightning_model import LightningDDGModel
from datasets.dataset import UniversalMutationDataset
from utils.pdb_utils import tied_featurize_mut

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--data", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--no-fp16-reduction", action="store_true")
parser.add_argument("--compare-reduction", action="store_true")
args = parser.parse_args()
if args.no_fp16_reduction:
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
model = LightningDDGModel.load_from_checkpoint(args.checkpoint, map_location="cpu", strict=True).eval().cuda()
activations, counts = {}, defaultdict(int)

def capture(name, value):
    activations[f"{name}_{counts[name]}"] = value.detach().float().cpu().numpy()
    counts[name] += 1

model.model.feature_extractor.esmfold.esm.register_forward_hook(
    lambda module, inputs, output: capture("esm_last", output["representations"][36]))
def capture_trunk(module, inputs, output):
    capture("trunk_sequence", output[0])
    capture("trunk_pair", output[1])

model.model.feature_extractor.register_forward_hook(capture_trunk)
model.model.structure_encoder.register_forward_hook(lambda module, inputs, output: capture("structure", output))
model.model.pooling_layer.register_forward_hook(lambda module, inputs, output: capture("pool", output))
model.model.ddg_head.register_forward_hook(lambda module, inputs, output: capture("ddg", output))
dataset = UniversalMutationDataset(args.data)
with torch.no_grad():
    for sample in dataset:
        model(tied_featurize_mut([sample], device="cuda:0"))
np.savez(args.output, **activations)
Path(args.output + ".json").write_text(json.dumps({"torch": torch.__version__,
    "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction}, indent=2))

if args.compare_reduction:
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    activations.clear()
    counts.clear()
    with torch.no_grad():
        for sample in dataset:
            model(tied_featurize_mut([sample], device="cuda:0"))
    np.savez(args.output + ".no-reduction.npz", **activations)
