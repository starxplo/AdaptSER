"""Utility functions."""

import os
import random
import logging
import numpy as np
import torch
from sklearn.metrics import recall_score, f1_score, confusion_matrix


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_logger(name: str, level=logging.INFO):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def compute_metrics(preds, labels, num_classes):
    """
    Returns:
        wa: weighted accuracy
        ua: unweighted accuracy (mean per-class recall) -- main metric for SER
        f1: weighted F1
    """
    preds = np.array(preds)
    labels = np.array(labels)

    # UA = mean per-class recall
    ua = recall_score(labels, preds, average="macro", zero_division=0)
    wa = (preds == labels).mean()
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    return {"ua": ua, "wa": wa, "f1": f1, "cm": cm}


def load_yaml_config(path: str):
    """Load YAML config with inheritance support (via 'defaults' key)."""
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f)

    if "defaults" in cfg:
        base_name = cfg.pop("defaults")[0]
        base_path = os.path.join(os.path.dirname(path), f"{base_name}.yaml")
        with open(base_path) as f:
            base_cfg = yaml.safe_load(f)
        # Merge: child overrides parent
        base_cfg = _deep_update(base_cfg, cfg)
        cfg = base_cfg

    return _dict_to_namespace(cfg)


def _deep_update(base, override):
    """Recursively merge override into base."""
    import copy
    result = copy.deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_update(result[k], v)
        else:
            result[k] = v
    return result


def _dict_to_namespace(d):
    """Convert nested dict to SimpleNamespace for dot-access."""
    from types import SimpleNamespace
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _dict_to_namespace(v) for k, v in d.items()})
    return d
