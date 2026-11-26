from omegaconf import OmegaConf
from utils.config import save_config, load_config


def test_configuration_roundtrip(tmp_path):
    path = tmp_path / "config.yaml"
    cfg = OmegaConf.create({"train": {"batch_size": 2}, "model": {"name": "test"}})
    save_config(cfg, str(path))
    assert load_config(str(path)) == cfg
