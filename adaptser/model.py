"""
AdaptSER main model.

Pipeline:
  Audio → WavLM → BoundaryPredictor → SoftSegmentPooling
        → SpeakerAdversarial → TransformerEncoder → EmotionClassifier
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMModel

from .boundary import BoundaryPredictor, SoftSegmentPooling
from .adversarial import GradientReversalLayer, SpeakerClassifier


class AdaptSERModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # WavLM backbone
        self.wavlm = WavLMModel.from_pretrained(config.model.wavlm_model)
        wavlm_dim = self.wavlm.config.hidden_size  # 1024 for wavlm-large

        if config.model.freeze_wavlm:
            for p in self.wavlm.parameters():
                p.requires_grad = False

        # Project WavLM features to model dim
        self.feat_proj = nn.Linear(wavlm_dim, config.model.d_model)
        self.feat_norm = nn.LayerNorm(config.model.d_model)

        # Boundary predictor
        self.boundary_pred = BoundaryPredictor(
            input_dim=config.model.d_model,
            hidden_dim=config.model.boundary_hidden,
            kernel_size=config.model.boundary_kernel_size,
        )

        # Soft segmentation pooling
        self.seg_pool = SoftSegmentPooling(
            max_segments=config.model.max_segments,
            min_segment_len=config.model.min_segment_len,
        )

        # Speaker adversarial branch (gradient reversal)
        num_speakers = getattr(config.dataset, "num_speakers", 10)
        self.grl = GradientReversalLayer(alpha=config.model.grl_alpha)
        self.spk_clf = SpeakerClassifier(
            input_dim=config.model.d_model,
            num_speakers=num_speakers,
        )

        # Segment-level Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.model.d_model,
            nhead=config.model.nhead,
            dim_feedforward=config.model.dim_feedforward,
            dropout=config.model.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.model.num_layers,
        )

        # Classification head
        num_classes = config.dataset.num_classes
        self.classifier = nn.Sequential(
            nn.Linear(config.model.d_model, config.model.d_model // 2),
            nn.ReLU(),
            nn.Dropout(config.model.dropout),
            nn.Linear(config.model.d_model // 2, num_classes),
        )

    def forward(self, waveforms, attention_mask=None, speaker_ids=None):
        """
        Args:
            waveforms: (B, T_audio) raw waveform, 16kHz
            attention_mask: (B, T_audio) optional padding mask
            speaker_ids: (B,) optional speaker labels for adversarial training

        Returns:
            emotion_logits: (B, num_classes)
            boundary_probs: (B, T_frames) for boundary loss
            speaker_logits: (B, num_speakers) if speaker_ids provided else None
        """
        # Extract WavLM features
        out = self.wavlm(
            waveforms,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # Use a specific layer's output
        # clamp in case config has an out-of-range value
        layer_idx = min(self.config.model.wavlm_layer, len(out.hidden_states) - 1)
        hidden = out.hidden_states[layer_idx]  # (B, T_frames, wavlm_dim)

        # Project + normalize
        feats = self.feat_norm(self.feat_proj(hidden))  # (B, T, d_model)

        # Predict boundaries
        boundary_probs = self.boundary_pred(feats)  # (B, T)

        # Soft segmentation pooling
        seg_feats, seg_mask = self.seg_pool(
            feats, boundary_probs, training=self.training
        )  # (B, S, d_model)

        # Convert mask to attention mask for Transformer (True = ignore)
        key_padding_mask = ~seg_mask  # (B, S)

        # Transformer over segments
        enc_out = self.transformer(
            seg_feats, src_key_padding_mask=key_padding_mask
        )  # (B, S, d_model)

        # Mean pool over valid segments
        valid = seg_mask.float().unsqueeze(-1)  # (B, S, 1)
        utt_repr = (enc_out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)

        # Emotion classification
        emotion_logits = self.classifier(utt_repr)

        # Speaker adversarial
        speaker_logits = None
        if self.training and speaker_ids is not None:
            reversed_repr = self.grl(utt_repr)
            speaker_logits = self.spk_clf(reversed_repr)

        return emotion_logits, boundary_probs, speaker_logits

    def predict(self, waveforms, attention_mask=None):
        """Inference only — returns predicted class indices."""
        self.eval()
        with torch.no_grad():
            logits, _, _ = self.forward(waveforms, attention_mask)
            return logits.argmax(dim=-1)
