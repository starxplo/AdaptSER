#!/usr/bin/env python3
"""
Main training script for AdaptSER.

Usage:
    python train.py --config configs/iemocap_4class.yaml
    python train.py --config configs/meld_7class.yaml --seed 1234
"""

import argparse
import os
import sys

import torch
import torch.optim as optim
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from adaptser.model import AdaptSERModel
from adaptser.losses import AdaptSERLoss
from adaptser.dataset import IEMOCAPDataset, MELDDataset
from adaptser.utils import set_seed, get_logger, compute_metrics, load_yaml_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    p.add_argument("--session", type=int, default=1, help="IEMOCAP test session (1-5)")
    p.add_argument("--no_wandb", action="store_true")
    return p.parse_args()


def get_dataloaders(config, session_idx=1):
    name = config.dataset.name

    if name == "iemocap":
        train_ds = IEMOCAPDataset(config.dataset.data_dir, session_idx, split="train")
        val_ds = IEMOCAPDataset(config.dataset.data_dir, session_idx, split="test")
        # add num_speakers to config
        config.dataset.num_speakers = len(train_ds.spk2id)
    elif name == "meld":
        train_ds = MELDDataset(config.dataset.data_dir, split="train")
        val_ds = MELDDataset(config.dataset.data_dir, split="dev")
        config.dataset.num_speakers = len(train_ds.spk2id)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=train_ds.collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=val_ds.collate_fn,
    )
    return train_loader, val_loader


def train_epoch(model, loader, optimizer, criterion, device, step, config, logger, use_wandb=False):
    model.train()
    total_loss = 0.0
    preds, labels = [], []

    for batch_idx, (wavs, emo_labels, spk_ids, attn_mask, _) in enumerate(loader):
        wavs = wavs.to(device)
        emo_labels = emo_labels.to(device)
        spk_ids = spk_ids.to(device)
        attn_mask = attn_mask.to(device)

        optimizer.zero_grad()

        emo_logits, boundary_probs, spk_logits = model(
            wavs, attention_mask=attn_mask, speaker_ids=spk_ids
        )

        loss, loss_dict = criterion(
            emo_logits, emo_labels, boundary_probs, spk_logits, spk_ids
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.clip_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        preds.extend(emo_logits.argmax(dim=-1).cpu().tolist())
        labels.extend(emo_labels.cpu().tolist())

        step += 1
        if batch_idx % config.logging.log_interval == 0:
            logger.info(
                f"  step {step:5d} | loss {loss.item():.4f} "
                f"| emo {loss_dict['emo']:.4f} | bnd {loss_dict['boundary']:.4f}"
            )

    metrics = compute_metrics(preds, labels, config.dataset.num_classes)
    return total_loss / len(loader), metrics, step


@torch.no_grad()
def evaluate(model, loader, criterion, device, config):
    model.eval()
    total_loss = 0.0
    preds, labels = [], []

    for wavs, emo_labels, spk_ids, attn_mask, _ in loader:
        wavs = wavs.to(device)
        emo_labels = emo_labels.to(device)
        attn_mask = attn_mask.to(device)

        emo_logits, boundary_probs, _ = model(wavs, attention_mask=attn_mask)
        loss, _ = criterion(emo_logits, emo_labels, boundary_probs)

        total_loss += loss.item()
        preds.extend(emo_logits.argmax(dim=-1).cpu().tolist())
        labels.extend(emo_labels.cpu().tolist())

    metrics = compute_metrics(preds, labels, config.dataset.num_classes)
    return total_loss / len(loader), metrics


def main():
    args = parse_args()
    config = load_yaml_config(args.config)

    if args.seed is not None:
        config.training.seed = args.seed
    set_seed(config.training.seed)

    logger = get_logger("adaptser")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    train_loader, val_loader = get_dataloaders(config, session_idx=args.session)

    model = AdaptSERModel(config).to(device)
    criterion = AdaptSERLoss(config)

    # Separate LR for WavLM backbone vs. rest of model
    backbone_params = list(model.wavlm.parameters())
    head_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("wavlm")
    ]
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": config.training.wavlm_lr},
        {"params": head_params, "lr": config.training.lr},
    ], weight_decay=config.training.weight_decay)

    # Note: using CosineAnnealingLR; linear warmup handled via param group lr scaling
    # TODO: switch to get_cosine_schedule_with_warmup from transformers for cleaner warmup
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.max_epochs,
        eta_min=config.training.min_lr,
    )

    os.makedirs("checkpoints", exist_ok=True)
    best_ua = 0.0
    patience_cnt = 0
    step = 0

    for epoch in range(1, config.training.max_epochs + 1):
        logger.info(f"\nEpoch {epoch}/{config.training.max_epochs}")
        train_loss, train_metrics, step = train_epoch(
            model, train_loader, optimizer, criterion, device, step, config, logger
        )
        val_loss, val_metrics = evaluate(model, val_loader, criterion, device, config)
        scheduler.step()

        logger.info(
            f"Train | loss {train_loss:.4f} | UA {train_metrics['ua']:.4f} | WA {train_metrics['wa']:.4f}"
        )
        logger.info(
            f"Val   | loss {val_loss:.4f} | UA {val_metrics['ua']:.4f} | WA {val_metrics['wa']:.4f}"
        )

        if val_metrics["ua"] > best_ua:
            best_ua = val_metrics["ua"]
            patience_cnt = 0
            ckpt_path = f"checkpoints/best_sess{args.session}.pt"
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_ua": best_ua,
                "config": config,
            }, ckpt_path)
            logger.info(f"  -> New best UA: {best_ua:.4f}, saved to {ckpt_path}")
        else:
            patience_cnt += 1
            if patience_cnt >= config.training.patience:
                logger.info(f"Early stopping after {epoch} epochs")
                break

    logger.info(f"\nBest validation UA: {best_ua:.4f}")


if __name__ == "__main__":
    main()
