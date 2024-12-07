#!/usr/bin/env python3
"""
Prepare MELD dataset.

Usage:
    python scripts/prepare_meld.py \
        --data_dir /path/to/MELD.Raw \
        --out_dir data/meld
"""

import argparse
import json
import os
import pickle

import lmdb
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from tqdm import tqdm


EMOTION_MAP = {
    "neutral": "neutral",
    "surprise": "surprise",
    "fear": "fear",
    "sadness": "sadness",
    "joy": "joy",
    "disgust": "disgust",
    "anger": "anger",
}


def load_audio(wav_path, target_sr=16000):
    try:
        wav, sr = sf.read(wav_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != target_sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        return wav.astype(np.float32), target_sr
    except Exception as e:
        print(f"  Error loading {wav_path}: {e}")
        return None, target_sr


def process_split(data_dir, split, env_txn, records_out):
    csv_path = os.path.join(data_dir, f"{split}_sent_emo.csv")
    wav_dir = os.path.join(data_dir, split)

    df = pd.read_csv(csv_path)

    for _, row in tqdm(df.iterrows(), total=len(df), desc=split):
        utt_id = f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}"
        emotion = EMOTION_MAP.get(row["Emotion"].lower())
        if emotion is None:
            continue

        wav_path = os.path.join(
            wav_dir,
            f"dia{row['Dialogue_ID']}_utt{row['Utterance_ID']}.mp4",
        )
        # MELD has mp4 files; we read audio track via soundfile/ffmpeg
        # If soundfile fails, skip
        wav, sr = load_audio(wav_path)
        if wav is None:
            continue

        env_txn.put(utt_id.encode(), pickle.dumps((wav, sr)))
        records_out.append({
            "utt_id": utt_id,
            "emotion": emotion,
            "speaker": str(row.get("Speaker", "UNK")),
            "dialogue": int(row["Dialogue_ID"]),
            "utterance": int(row["Utterance_ID"]),
        })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", default="data/meld")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    lmdb_path = os.path.join(args.out_dir, "features.lmdb")
    env = lmdb.open(lmdb_path, map_size=15 * 1024**3)

    with env.begin(write=True) as txn:
        for split in ["train", "dev", "test"]:
            records = []
            process_split(args.data_dir, split, txn, records)
            out_path = os.path.join(args.out_dir, f"{split}.json")
            with open(out_path, "w") as f:
                json.dump(records, f, indent=2)
            print(f"{split}: {len(records)} utterances")

    print(f"\nDone. Data written to {args.out_dir}")


if __name__ == "__main__":
    main()
