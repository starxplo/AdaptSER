#!/usr/bin/env python3
"""
Prepare IEMOCAP dataset for AdaptSER.

Usage:
    python scripts/prepare_iemocap.py \
        --data_dir /path/to/IEMOCAP_full_release \
        --out_dir data/iemocap

This script:
  1. Parses utterance-level annotations (emotion labels, speaker ID)
  2. Loads raw audio at 16kHz
  3. Stores waveforms in an LMDB database for fast loading
  4. Writes train/test JSON files per session
"""

import argparse
import json
import os
import pickle
import re

import lmdb
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm


# Map raw IEMOCAP labels to our 4-class set
LABEL_MAP = {
    "ang": "angry",
    "hap": "happy",
    "exc": "happy",  # excited -> happy
    "sad": "sad",
    "neu": "neutral",
    # these are excluded from 4-class setup
    "dis": None,
    "fea": None,
    "sur": None,
    "xxx": None,
    "fru": None,
    "oth": None,
}


def parse_session(session_dir):
    """Parse all emotion annotations for one IEMOCAP session."""
    anno_dir = os.path.join(session_dir, "dialog", "EmoEvaluation")
    records = []

    for fname in sorted(os.listdir(anno_dir)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(anno_dir, fname)) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("["):
                    continue
                # Format: [start - end] utt_id category [v, a, d]
                m = re.match(
                    r"\[(\S+) - (\S+)\]\s+(\S+)\s+(\w+)\s+\[.*\]", line
                )
                if not m:
                    continue
                start, end, utt_id, emo_raw = m.groups()
                emotion = LABEL_MAP.get(emo_raw.lower())
                if emotion is None:
                    continue  # skip non-4-class emotions

                # Figure out audio path
                dialog_id = "_".join(utt_id.split("_")[:-1])
                # Speaker is the last char before the utterance number: M/F
                # e.g. Ses01F_impro01_F001 -> speaker = Ses01F
                speaker = utt_id.split("_")[0]

                records.append({
                    "utt_id": utt_id,
                    "emotion": emotion,
                    "speaker": speaker,
                    "dialog": dialog_id,
                    "start": float(start),
                    "end": float(end),
                })

    return records


def load_audio(session_dir, utt_id, target_sr=16000):
    """Load audio for a given utterance ID."""
    dialog_id = "_".join(utt_id.split("_")[:-1])
    wav_path = os.path.join(
        session_dir, "sentences", "wav", dialog_id, f"{utt_id}.wav"
    )
    if not os.path.exists(wav_path):
        return None, target_sr

    wav, sr = sf.read(wav_path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)  # stereo to mono
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    return wav.astype(np.float32), target_sr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Path to IEMOCAP_full_release")
    parser.add_argument("--out_dir", default="data/iemocap")
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Open LMDB
    lmdb_path = os.path.join(args.out_dir, "features.lmdb")
    env = lmdb.open(lmdb_path, map_size=20 * 1024**3)  # 20GB max

    all_records = []
    session_records = {}

    for sess_num in range(1, 6):
        sess_dir = os.path.join(args.data_dir, f"Session{sess_num}")
        if not os.path.exists(sess_dir):
            print(f"Warning: Session {sess_num} not found at {sess_dir}")
            continue

        records = parse_session(sess_dir)
        session_records[sess_num] = records
        all_records.extend(records)
        print(f"Session {sess_num}: {len(records)} utterances")

    # Write audio to LMDB
    print("\nWriting audio to LMDB...")
    with env.begin(write=True) as txn:
        for rec in tqdm(all_records):
            utt_id = rec["utt_id"]
            sess_num = int(utt_id[3])  # Ses0X...
            sess_dir = os.path.join(args.data_dir, f"Session{sess_num}")
            wav, sr = load_audio(sess_dir, utt_id, args.sr)
            if wav is None:
                continue
            txn.put(utt_id.encode(), pickle.dumps((wav, sr)))

    # Write per-session JSON files (leave-one-session-out)
    for test_sess in range(1, 6):
        sess_out = os.path.join(args.out_dir, f"session_{test_sess}")
        os.makedirs(sess_out, exist_ok=True)

        train_records = []
        test_records = []
        for sess_num, records in session_records.items():
            if sess_num == test_sess:
                test_records.extend(records)
            else:
                train_records.extend(records)

        with open(os.path.join(sess_out, "train.json"), "w") as f:
            json.dump(train_records, f, indent=2)
        with open(os.path.join(sess_out, "test.json"), "w") as f:
            json.dump(test_records, f, indent=2)

        print(
            f"Session {test_sess}: train={len(train_records)}, test={len(test_records)}"
        )

    print(f"\nDone. Data written to {args.out_dir}")


if __name__ == "__main__":
    main()
