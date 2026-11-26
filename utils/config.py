# https://github.com/BytedProtein/ByProt/blob/dd279dc85f76ee2c28c819b71bf3911b90159f0a/src/byprot/utils/config.py
import os
import logging
from omegaconf import OmegaConf, DictConfig
from pytorch_lightning.utilities import rank_zero_only


def get_logger(name=__name__) -> logging.Logger:
    """Initializes multi-GPU-friendly python command line logger."""

    logger = logging.getLogger(name)

    # this ensures all logging levels get marked with the rank zero decorator
    # otherwise logs would get multiplied for each GPU process in multi-GPU setup
    for level in (
        "debug",
        "info",
        "warning",
        "error",
        "exception",
        "fatal",
        "critical",
    ):
        setattr(logger, level, rank_zero_only(getattr(logger, level)))

    return logger


def load_config(config_path: str, overrides: list = None) -> DictConfig:
    """add config file and apply overrides"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config file not found: {config_path}")
    
    # load base config
    cfg = OmegaConf.load(config_path)
    
    # parse environment variables
    cfg = OmegaConf.create(OmegaConf.to_yaml(cfg, resolve=True))
    
    # apply command line overrides
    if overrides:
        override_cfg = OmegaConf.from_dotlist(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)
    
    return cfg


def save_config(cfg: DictConfig, save_path: str):
    """save config to file"""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, 'w') as f:
        f.write(OmegaConf.to_yaml(cfg))

def compose_config(**kwds):
    return OmegaConf.create(kwds)


def merge_config(config, override_config):
    return OmegaConf.merge(config, override_config)




def to_plain_config(value):
    """Convert legacy config objects to YAML-safe metadata without changing checkpoints."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, dict):
        return {key: to_plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain_config(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, '__dict__'):
        return to_plain_config(vars(value))
    raise TypeError(f"Unsupported configuration value: {type(value).__name__}")
