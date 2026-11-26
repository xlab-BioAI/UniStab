import json
import numpy as np
import pandas as pd
import pytest
import torch

from unistab.data import read_input
from unistab.evaluation import evaluate
from unistab import prediction


def csv_file(tmp_path, **columns):
    path = tmp_path / "input.csv"
    pd.DataFrame(columns).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("columns,match", [
    ({"wt_seq": ["ACD"]}, "Missing CSV columns"),
    ({"wt_seq": [], "mut_seq": []}, "no samples"),
    ({"wt_seq": [""], "mut_seq": ["ACD"]}, "row 2"),
    ({"wt_seq": ["ACD"], "mut_seq": ["AcD"]}, "row 2"),
    ({"wt_seq": ["ACD"], "mut_seq": ["ACD"], "ddG_ML": ["bad"]}, "ddG_ML"),
    ({"wt_seq": ["ACD"], "mut_seq": ["ACD"], "predicted_ddg": [1]}, "reserved"),
])
def test_invalid_input(tmp_path, columns, match):
    with pytest.raises(ValueError, match=match):
        read_input(csv_file(tmp_path, **columns))


def test_metrics_edges():
    assert evaluate([1], [np.nan])["n"] == 0
    assert evaluate([1], [2])["mae"] == 1
    assert evaluate([1], [2])["pcc"] is None
    assert evaluate([1, 2], [3, 3])["pcc"] is None
    assert evaluate([1, 2, 3], [2, np.nan, 4])["n"] == 2


class DummyModel:
    def __call__(self, batch):
        # Predict a deterministic property to verify row alignment through batches.
        return {"ddg": batch["mut_mask"].sum(-1).float() - batch["wt_mask"].sum(-1)}


@pytest.mark.parametrize("labels", [None, [1.0, np.nan, -1.0]])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_row_preserving_predictions(tmp_path, monkeypatch, labels, batch_size):
    monkeypatch.setattr(prediction, "load_model", lambda *args: DummyModel())
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    columns = dict(wt_seq=["ACD"] * 3, mut_seq=["ACDE", "ACD", "AC"], WT_name=["b", "a", "b"], extra=[3, 1, 2])
    if labels is not None:
        columns["ddG_ML"] = labels
    source = csv_file(tmp_path, **columns)
    output = tmp_path / "out"
    result = prediction.run_inference(checkpoint, source, output, device="cpu", batch_size=batch_size,
                                      label_sign="positive-stabilizing")
    frame = pd.read_csv(output / "Test_predictions.csv")
    assert frame.WT_name.tolist() == ["b", "a", "b"]
    assert frame.extra.tolist() == [3, 1, 2]
    np.testing.assert_array_equal(result["predictions"], [1, 0, -1])
    metrics = json.loads((output / "Test_metrics.json").read_text())
    assert metrics["n"] == (0 if labels is None else 2)
    if labels is not None:
        np.testing.assert_allclose(result["targets"], [-1, np.nan, 1])


def test_batch_failure_writes_no_output(tmp_path, monkeypatch):
    class Broken:
        def __call__(self, batch):
            raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(prediction, "load_model", lambda *args: Broken())
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    source = csv_file(tmp_path, wt_seq=["ACD"], mut_seq=["ACE"])
    with pytest.raises(RuntimeError, match="batch 1.*row 2.*out of memory"):
        prediction.run_inference(checkpoint, source, tmp_path / "out", device="cpu")
    assert not (tmp_path / "out").exists()


def test_literal_na_sequences_and_leading_zero_identifiers(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("WT_name,wt_seq,mut_seq,metadata,ddG_ML\n001,NA,NA,NA,\n")
    frame = read_input(source)
    assert frame.iloc[0].to_dict() == dict(WT_name="001", wt_seq="NA", mut_seq="NA", metadata="NA", ddG_ML="")
    monkeypatch.setattr(prediction, "load_model", lambda *args: DummyModel())
    checkpoint = tmp_path / "model.ckpt"; checkpoint.touch()
    prediction.run_inference(checkpoint, source, tmp_path / "out", device="cpu")
    import csv
    with (tmp_path / "out/Test_predictions.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["WT_name"] == "001" and row["metadata"] == "NA"
