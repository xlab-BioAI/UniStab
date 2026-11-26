"""Enforce the fixed cross-environment prediction regression tolerance."""
import argparse
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("baseline")
parser.add_argument("candidate")
args = parser.parse_args()
a = np.load(args.baseline)["predictions"]
b = np.load(args.candidate)["predictions"]
np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-3)
print(f"PASS: {len(a)} predictions; max absolute difference={np.max(np.abs(a-b)):.8g}")
