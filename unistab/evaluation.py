"""Evaluation uses only finite experimental labels; predictions are never filtered."""
import numpy as np
from scipy.stats import pearsonr, spearmanr


def evaluate(predictions, targets):
    predictions, targets = np.asarray(predictions), np.asarray(targets)
    valid = np.isfinite(targets)
    pred, target = predictions[valid], targets[valid]
    result = dict(n=int(valid.sum()), pcc=None, spearman=None, rmse=None, mae=None)
    if len(pred) == 0:
        result["correlation_unavailable_reason"] = "No experimental labels"
        return result
    result.update(rmse=float(np.sqrt(np.mean((pred - target) ** 2))),
                  mae=float(np.mean(np.abs(pred - target))))
    if len(pred) < 2 or np.std(pred) == 0 or np.std(target) == 0:
        result["correlation_unavailable_reason"] = "At least two nonconstant paired values are required"
    else:
        result.update(pcc=float(pearsonr(pred, target)[0]), spearman=float(spearmanr(pred, target)[0]))
    return result
