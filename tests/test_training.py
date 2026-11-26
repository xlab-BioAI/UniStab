"""Exercise Lightning hooks without downloading the 3B parameter model."""
from types import SimpleNamespace
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from src import lightning_model


def test_lightning_training_validation(monkeypatch, tmp_path):
    class Tiny(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)
        def forward(self, batch):
            return {"ddg": self.linear(batch["features"]).reshape(-1)}
    monkeypatch.setattr(lightning_model, "V2Model", Tiny)
    config = SimpleNamespace(train=SimpleNamespace(lr=0.001, weight_decay=0.0))
    model = lightning_model.LightningDDGModel(config)
    loader = DataLoader([{"features": torch.tensor([float(i), 1.]), "ddg": torch.tensor([float(i)])} for i in range(5)], batch_size=2)
    from pytorch_lightning.loggers import TensorBoardLogger
    trainer = pl.Trainer(accelerator="cpu", devices=1, max_epochs=1, logger=TensorBoardLogger(str(tmp_path)),
                         enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, num_sanity_val_steps=0)
    trainer.fit(model, loader, loader)
    assert model.val_preds.shape == (5,)
    assert torch.isfinite(model.val_preds).all()

    hparams = next(tmp_path.rglob("hparams.yaml")).read_text()
    assert "!!python" not in hparams
    assert "weight_decay" in hparams
