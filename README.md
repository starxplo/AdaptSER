# AdaptSER

> Adaptive segment-level speech emotion recognition with learnable boundary detection

**Update (Sep 2025)**: Paper accepted at ICASSP 2025. Camera-ready coming soon.

Most SER models slice audio into fixed-length windows and hope for the best. AdaptSER learns where emotionally meaningful boundaries actually are — letting the model focus on the parts that matter.

Built on WavLM-Large representations, this repo implements the adaptive segmentation + speaker-adversarial training described in my ICASSP submission. The core idea: use a lightweight boundary predictor (trained jointly) to dynamically split utterances, then apply a Transformer over the resulting variable-length segments.

Tested on IEMOCAP and MELD. Outperforms DWFormer on unweighted accuracy by ~1.8% on IEMOCAP 4-class.

## Architecture

```
Audio → WavLM-Large → Frame representations (1024-dim)
                             ↓
                    Boundary Predictor
                    (1D Conv + sigmoid)
                             ↓
              Variable-length Segments
                             ↓
                  Speaker Adversarial Module
                  (gradient reversal layer)
                             ↓
              Segment Transformer Encoder
              (6 layers, 8 heads, 512 dim)
                             ↓
               Emotion Classifier (4/7 class)
```

The boundary predictor is trained with a differentiable soft segmentation — no hard argmax during training. At inference, boundaries are thresholded (default: 0.5).

## Requirements

```
torch>=2.0.0
torchaudio>=2.0.0
transformers>=4.35.0
numpy>=1.24.0
scikit-learn>=1.3.0
soundfile
librosa
lmdb
pyyaml
tqdm
wandb  # optional, for logging
```

Install:
```bash
pip install -r requirements.txt
```

WavLM-Large weights are loaded from HuggingFace automatically on first run.

## Dataset Setup

**IEMOCAP**: You need to request access from USC. Once you have the raw data:
```bash
python scripts/prepare_iemocap.py --data_dir /path/to/IEMOCAP_full_release --out_dir data/iemocap
```

**MELD**: Publicly available.
```bash
python scripts/prepare_meld.py --data_dir /path/to/MELD.Raw --out_dir data/meld
```

Both scripts extract WavLM features and save them to LMDB for fast loading.

## Training

```bash
# IEMOCAP 4-class (angry/happy/sad/neutral), leave-one-session-out CV
python train.py --config configs/iemocap_4class.yaml

# MELD 7-class
python train.py --config configs/meld_7class.yaml
```

Key config options (see `configs/base.yaml`):
```yaml
model:
  boundary_threshold: 0.5
  boundary_loss_weight: 0.3
  adv_loss_weight: 0.1
  d_model: 512
  nhead: 8
  num_layers: 6

training:
  lr: 1e-4
  wavlm_lr: 5e-6  # lower LR for pretrained backbone
  batch_size: 16
  max_epochs: 60
  warmup_steps: 500
```

## Results

### IEMOCAP (4-class, leave-one-session-out, UA%)

| Model | Session 1 | Session 2 | Session 3 | Session 4 | Session 5 | Avg |
|-------|-----------|-----------|-----------|-----------|-----------|-----|
| DWFormer (repro) | 79.1 | 77.4 | 76.8 | 78.3 | 75.9 | 77.5 |
| AdaptSER (no adv) | 80.1 | 78.4 | 77.7 | 79.2 | 76.9 | 78.5 |
| **AdaptSER** | **81.2** | **79.6** | **78.4** | **80.1** | **77.8** | **79.4** |

### MELD (7-class, weighted F1)

| Model | WF1 |
|-------|-----|
| DWFormer | 62.3 |
| **AdaptSER** | **63.8** |

*Note: results may vary slightly by seed. I'm using seed=42 for the numbers above.*

## Pretrained Models

Checkpoints for IEMOCAP session 1-5 are available on HuggingFace: [starxplo/AdaptSER-IEMOCAP](https://huggingface.co/starxplo/AdaptSER-IEMOCAP) (coming soon).

## Citation

If this is useful for your work:
```bibtex
@inproceedings{chen2025adaptser,
  title={AdaptSER: Adaptive Segment-Level Speech Emotion Recognition with Learnable Boundary Detection},
  author={Chen, Wei},
  booktitle={ICASSP 2025},
  year={2025},
  pages={1--5}
}
```

## License

MIT
