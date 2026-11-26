import sys
from types import SimpleNamespace
import pytest
import torch
from unistab.loading import load_model, select_device


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.ckpt", "cpu")


def test_strict_checkpoint_failure(tmp_path, monkeypatch):
    path = tmp_path / "wrong.ckpt"; path.touch()
    class Model:
        @staticmethod
        def load_from_checkpoint(path, **kwargs):
            assert kwargs == {"map_location": "cpu", "strict": True}
            raise RuntimeError("Missing key(s): ddg_head.weight")
    monkeypatch.setitem(sys.modules, "src.lightning_model", SimpleNamespace(LightningDDGModel=Model))
    with pytest.raises(RuntimeError, match="Missing key.*ddg_head"):
        load_model(path, "cpu")


def test_gpu_default(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert str(select_device()) == "cuda:0"
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No CUDA"):
        select_device()
