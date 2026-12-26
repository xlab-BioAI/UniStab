"""Checkpoint-compatible wrapper for UniStab prediction."""
import pytorch_lightning as pl
from model.unistab import V2Model, V2ModelConfig


class LightningDDGModel(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = V2Model(config)
        self.save_hyperparameters(logger=False)

    def forward(self, batch):
        return self.model(batch)
