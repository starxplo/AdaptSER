"""
Dataset classes for IEMOCAP and MELD.

Both datasets are loaded from pre-extracted LMDB files containing WavLM
features (or raw waveforms if --raw flag is passed to prepare scripts).
"""

import os
import json
import pickle
import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

# Emotion label mappings
IEMOCAP_EMOTIONS = {
    "ang": 0, "angry": 0,
    "hap": 1, "happy": 1, "exc": 1,  # merge excited with happy
    "sad": 2, "sadness": 2,
    "neu": 3, "neutral": 3,
}

MELD_EMOTIONS = {
    "neutral": 0,
    "surprise": 1,
    "fear": 2,
    "sadness": 3,
    "joy": 4,
    "disgust": 5,
    "anger": 6,
}


class IEMOCAPDataset(Dataset):
    """
    IEMOCAP dataset loader.

    Expects data prepared by scripts/prepare_iemocap.py:
      data/iemocap/
        session_{1..5}/
          train.json   (list of {utt_id, emotion, speaker, audio_path})
          test.json
        features.lmdb  (keys = utt_id, values = pickled (wav_array, sr))
    """

    def __init__(self, data_dir, session_idx, split="train", max_len_secs=10.0):
        self.data_dir = data_dir
        self.max_len = int(max_len_secs * 16000)
        self.split = split

        meta_path = os.path.join(data_dir, f"session_{session_idx}", f"{split}.json")
        with open(meta_path) as f:
            self.meta = json.load(f)

        # Filter to 4-class
        self.meta = [
            m for m in self.meta if m["emotion"].lower() in IEMOCAP_EMOTIONS
        ]

        lmdb_path = os.path.join(data_dir, "features.lmdb")
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

        # Build speaker ID mapping
        speakers = sorted(set(m["speaker"] for m in self.meta))
        self.spk2id = {s: i for i, s in enumerate(speakers)}

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        item = self.meta[idx]
        utt_id = item["utt_id"]

        with self.env.begin() as txn:
            raw = txn.get(utt_id.encode())
        wav, sr = pickle.loads(raw)

        # Trim or pad
        wav = torch.tensor(wav, dtype=torch.float32).squeeze()
        if wav.shape[0] > self.max_len:
            # Random crop during training, center crop during eval
            if self.split == "train":
                start = torch.randint(0, wav.shape[0] - self.max_len, (1,)).item()
            else:
                start = (wav.shape[0] - self.max_len) // 2
            wav = wav[start : start + self.max_len]

        label = IEMOCAP_EMOTIONS[item["emotion"].lower()]
        spk_id = self.spk2id.get(item["speaker"], 0)

        return wav, label, spk_id, utt_id

    @staticmethod
    def collate_fn(batch):
        wavs, labels, spk_ids, utt_ids = zip(*batch)
        max_len = max(w.shape[0] for w in wavs)

        padded = torch.zeros(len(wavs), max_len)
        mask = torch.zeros(len(wavs), max_len, dtype=torch.bool)
        for i, w in enumerate(wavs):
            padded[i, : w.shape[0]] = w
            mask[i, : w.shape[0]] = True

        return (
            padded,
            torch.tensor(labels),
            torch.tensor(spk_ids),
            mask,
            list(utt_ids),
        )


class MELDDataset(Dataset):
    """MELD dataset — similar structure to IEMOCAPDataset."""

    def __init__(self, data_dir, split="train", max_len_secs=10.0):
        self.data_dir = data_dir
        self.max_len = int(max_len_secs * 16000)
        self.split = split

        meta_path = os.path.join(data_dir, f"{split}.json")
        with open(meta_path) as f:
            self.meta = json.load(f)

        lmdb_path = os.path.join(data_dir, "features.lmdb")
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)

        speakers = sorted(set(m.get("speaker", "UNK") for m in self.meta))
        self.spk2id = {s: i for i, s in enumerate(speakers)}

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        item = self.meta[idx]
        utt_id = item["utt_id"]

        with self.env.begin() as txn:
            raw = txn.get(utt_id.encode())
        wav, sr = pickle.loads(raw)

        wav = torch.tensor(wav, dtype=torch.float32)
        if wav.shape[0] > self.max_len:
            if self.split == "train":
                start = torch.randint(0, wav.shape[0] - self.max_len, (1,)).item()
                wav = wav[start : start + self.max_len]
            else:
                wav = wav[: self.max_len]

        label = MELD_EMOTIONS.get(item["emotion"].lower(), 0)
        spk_id = self.spk2id.get(item.get("speaker", "UNK"), 0)

        return wav, label, spk_id, utt_id

    collate_fn = IEMOCAPDataset.collate_fn
