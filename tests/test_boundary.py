"""Unit tests for the boundary predictor module."""

import torch
import pytest
from adaptser.boundary import BoundaryPredictor, SoftSegmentPooling


def test_boundary_predictor_output_shape():
    B, T, D = 2, 100, 512
    model = BoundaryPredictor(input_dim=D, hidden_dim=64)
    x = torch.randn(B, T, D)
    out = model(x)
    assert out.shape == (B, T), f"Expected ({B}, {T}), got {out.shape}"


def test_boundary_predictor_range():
    B, T, D = 4, 80, 512
    model = BoundaryPredictor(input_dim=D)
    x = torch.randn(B, T, D)
    out = model(x)
    assert out.min() >= 0.0
    assert out.max() <= 1.0


def test_soft_pool_training_mode():
    B, T, D = 2, 128, 512
    pooler = SoftSegmentPooling(max_segments=16, min_segment_len=4)
    features = torch.randn(B, T, D)
    boundary_probs = torch.rand(B, T)

    segments, mask = pooler(features, boundary_probs, training=True)
    assert segments.ndim == 3
    assert mask.ndim == 2
    assert segments.shape[0] == B


def test_soft_pool_inference_mode():
    B, T, D = 2, 128, 512
    pooler = SoftSegmentPooling(max_segments=16, min_segment_len=4)
    features = torch.randn(B, T, D)
    boundary_probs = torch.rand(B, T)

    segments, mask = pooler(features, boundary_probs, training=False)
    assert segments.shape[0] == B
    # At least 1 segment per utterance
    assert mask.any(dim=1).all()


def test_boundary_gradient_flow():
    """Check that gradients flow back through the boundary predictor."""
    B, T, D = 2, 64, 128
    model = BoundaryPredictor(input_dim=D, hidden_dim=32)
    x = torch.randn(B, T, D, requires_grad=True)
    out = model(x)
    loss = out.mean()
    loss.backward()
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
