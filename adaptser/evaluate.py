"""Evaluation utilities — run on a saved checkpoint."""

import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader

from .model import AdaptSERModel
from .dataset import IEMOCAPDataset, MELDDataset
from .utils import compute_metrics, load_yaml_config, get_logger


def evaluate_checkpoint(ckpt_path: str, config=None, session_idx: int = 1):
    logger = get_logger("evaluate")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(ckpt_path, map_location=device)
    if config is None:
        config = ckpt["config"]

    model = AdaptSERModel(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    dataset_name = config.dataset.name
    if dataset_name == "iemocap":
        ds = IEMOCAPDataset(config.dataset.data_dir, session_idx, split="test")
    else:
        ds = MELDDataset(config.dataset.data_dir, split="test")

    loader = DataLoader(
        ds, batch_size=32, shuffle=False,
        num_workers=2, collate_fn=ds.collate_fn
    )

    all_preds, all_labels = [], []
    with torch.no_grad():
        for wavs, emo_labels, _, attn_mask, _ in loader:
            wavs = wavs.to(device)
            attn_mask = attn_mask.to(device)
            preds = model.predict(wavs, attn_mask)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(emo_labels.tolist())

    metrics = compute_metrics(all_preds, all_labels, config.dataset.num_classes)
    logger.info(f"UA: {metrics['ua']:.4f} | WA: {metrics['wa']:.4f} | F1: {metrics['f1']:.4f}")

    # Print confusion matrix
    emotions = config.dataset.emotions
    logger.info("\nConfusion matrix:")
    header = "       " + "  ".join(f"{e[:5]:>5}" for e in emotions)
    logger.info(header)
    for i, row in enumerate(metrics["cm"]):
        row_str = f"{emotions[i][:6]:>6} " + "  ".join(f"{v:5d}" for v in row)
        logger.info(row_str)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--session", type=int, default=1)
    args = parser.parse_args()

    config = load_yaml_config(args.config) if args.config else None
    evaluate_checkpoint(args.ckpt, config=config, session_idx=args.session)
