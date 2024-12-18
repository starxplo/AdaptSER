"""
Boundary predictor module.

Predicts soft segment boundaries over a sequence of frame-level features.
The predictor outputs a score in [0, 1] per frame; high score = boundary here.

During training we use a soft (differentiable) segmentation so gradients
flow back through the boundary decision. At inference time we threshold.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryPredictor(nn.Module):
    """Lightweight 1D CNN that predicts boundary probabilities per frame."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        kernel_size: int = 7,
        num_layers: int = 2,
    ):
        super().__init__()

        layers = []
        in_ch = input_dim
        for i in range(num_layers):
            layers += [
                nn.Conv1d(in_ch, hidden_dim, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
            ]
            in_ch = hidden_dim
        layers.append(nn.Conv1d(hidden_dim, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) frame-level features
        Returns:
            boundary_prob: (B, T) probabilities in [0, 1]
        """
        # Conv1d expects (B, D, T)
        h = x.transpose(1, 2)
        logits = self.net(h).squeeze(1)  # (B, T)
        return torch.sigmoid(logits)


class SoftSegmentPooling(nn.Module):
    """
    Pool frame features into variable-length segments using soft boundaries.

    During training: use softmax-weighted pooling within each "soft segment".
    During inference: hard boundary thresholding then mean pooling.

    This is the differentiable bit — the key to making boundary learning work.
    """

    def __init__(self, max_segments: int = 32, min_segment_len: int = 8):
        super().__init__()
        self.max_segments = max_segments
        self.min_segment_len = min_segment_len

    def forward(
        self,
        features: torch.Tensor,
        boundary_probs: torch.Tensor,
        training: bool = True,
    ):
        """
        Args:
            features: (B, T, D)
            boundary_probs: (B, T)
            training: use soft (True) or hard (False) segmentation

        Returns:
            segments: (B, S, D) where S <= max_segments
            seg_mask: (B, S) True for valid segments
        """
        if training:
            return self._soft_pool(features, boundary_probs)
        else:
            return self._hard_pool(features, boundary_probs)

    def _soft_pool(self, features, boundary_probs):
        B, T, D = features.shape

        # Create soft assignment weights using boundary probs as "reset" signals.
        # Each boundary starts a new segment via a cumulative soft partition.
        # Simple approach: linearly interpolate between learned boundaries.

        # TODO: this is a simplified version — the full paper uses a
        # recurrent soft segmentation. Should improve this later.

        # For now: segment into chunks defined by top-k boundary peaks,
        # but with smooth weights around the boundaries.
        boundaries = boundary_probs  # (B, T)

        # Penalize boundaries that are too close together
        # Use average pooling over min_segment_len windows
        min_pool = F.avg_pool1d(
            boundaries.unsqueeze(1),
            kernel_size=self.min_segment_len,
            stride=1,
            padding=self.min_segment_len // 2,
        ).squeeze(1)

        # Suppress boundaries in low-activation regions
        adjusted = boundaries * (1.0 - min_pool + boundaries)

        # Pick top max_segments positions as soft segment centers
        # weighted average feature per segment
        # (this is the simplification — full impl uses recurrent assignment)
        weights = adjusted / (adjusted.sum(dim=1, keepdim=True) + 1e-8)

        # Expand segments via sliding window around each boundary peak
        # For batch simplicity, use fixed-size segments (will fix in v2)
        seg_size = max(1, T // self.max_segments)
        num_segs = T // seg_size

        # Reshape features into segments
        # Trim to fit evenly
        T_trim = num_segs * seg_size
        feat_trimmed = features[:, :T_trim, :]  # (B, T_trim, D)
        seg_feats = feat_trimmed.view(B, num_segs, seg_size, D)

        # Weight within each segment by boundary probs
        seg_weights = weights[:, :T_trim].view(B, num_segs, seg_size)
        seg_weights = F.softmax(seg_weights, dim=-1).unsqueeze(-1)  # (B, S, seg_size, 1)

        pooled = (seg_feats * seg_weights).sum(dim=2)  # (B, S, D)

        mask = torch.ones(B, num_segs, dtype=torch.bool, device=features.device)
        return pooled, mask

    def _hard_pool(self, features, boundary_probs, threshold: float = 0.5):
        """Hard segmentation for inference."""
        B, T, D = features.shape
        all_segments = []
        all_masks = []

        for b in range(B):
            probs = boundary_probs[b]  # (T,)
            boundary_frames = (probs > threshold).nonzero(as_tuple=True)[0].tolist()

            # Build segment ranges
            starts = [0] + [f + 1 for f in boundary_frames]
            ends = boundary_frames + [T]

            segs = []
            for s, e in zip(starts, ends):
                if e - s < self.min_segment_len:
                    continue
                seg = features[b, s:e, :].mean(dim=0)  # mean pool
                segs.append(seg)

            if not segs:
                # Fallback: use whole utterance as one segment
                segs = [features[b].mean(dim=0)]

            segs = segs[: self.max_segments]
            all_segments.append(segs)

        # Pad to same length
        max_s = max(len(s) for s in all_segments)
        padded = torch.zeros(B, max_s, D, device=features.device)
        mask = torch.zeros(B, max_s, dtype=torch.bool, device=features.device)

        for b, segs in enumerate(all_segments):
            for i, seg in enumerate(segs):
                padded[b, i] = seg
                mask[b, i] = True

        return padded, mask


def suppress_short_segments(boundary_probs: torch.Tensor, min_frames: int = 5) -> torch.Tensor:
    """
    Post-processing: suppress boundary predictions that would create
    segments shorter than min_frames.
    
    Uses a simple non-maximum suppression approach.
    """
    B, T = boundary_probs.shape
    result = boundary_probs.clone()
    
    for b in range(B):
        probs = boundary_probs[b]
        # Find local maxima
        peaks = (probs[1:-1] > probs[:-2]) & (probs[1:-1] > probs[2:])
        peak_idx = peaks.nonzero(as_tuple=True)[0] + 1
        
        # Remove peaks that are too close together
        if len(peak_idx) > 1:
            keep = [peak_idx[0].item()]
            for idx in peak_idx[1:]:
                if idx.item() - keep[-1] >= min_frames:
                    keep.append(idx.item())
            # Zero out non-kept peaks
            mask = torch.zeros(T, device=boundary_probs.device)
            for k in keep:
                mask[k] = 1.0
            result[b] = result[b] * mask
    
    return result
