#!/usr/bin/env python3
"""
Quick inference on a single audio file.

Usage:
    python inference.py --ckpt checkpoints/best_sess1.pt --audio /path/to/audio.wav
"""

import argparse
import torch
import soundfile as sf
import librosa
import numpy as np

from adaptser.model import AdaptSERModel
from adaptser.utils import load_yaml_config

IEMOCAP_LABELS = ["angry", "happy", "sad", "neutral"]
MELD_LABELS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]


def load_audio(path: str, target_sr: int = 16000) -> torch.Tensor:
    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return torch.tensor(wav, dtype=torch.float32).unsqueeze(0)  # (1, T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    config = load_yaml_config(args.config) if args.config else ckpt["config"]

    model = AdaptSERModel(config)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    wav = load_audio(args.audio).to(device)
    pred_idx = model.predict(wav).item()

    labels = IEMOCAP_LABELS if config.dataset.num_classes == 4 else MELD_LABELS
    print(f"Predicted emotion: {labels[pred_idx]} (class {pred_idx})")


if __name__ == "__main__":
    main()
