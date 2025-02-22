"""Smoke test for the full AdaptSER model."""
import pytest
import torch
from types import SimpleNamespace


def make_config(num_classes=4):
    """Build a minimal config namespace for testing."""
    return SimpleNamespace(
        model=SimpleNamespace(
            wavlm_model="microsoft/wavlm-base",  # use base for faster tests
            wavlm_layer=6,
            freeze_wavlm=True,
            d_model=128,
            nhead=4,
            num_layers=2,
            dim_feedforward=256,
            dropout=0.1,
            boundary_hidden=64,
            boundary_kernel_size=5,
            boundary_threshold=0.5,
            min_segment_len=4,
            max_segments=16,
            adv_loss_weight=0.1,
            grl_alpha=1.0,
        ),
        dataset=SimpleNamespace(
            num_classes=num_classes,
            num_speakers=5,
        ),
        training=SimpleNamespace(
            boundary_loss_weight=0.3,
        )
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="model test requires GPU or pre-downloaded WavLM weights"
)
def test_model_forward():
    from adaptser.model import AdaptSERModel
    config = make_config()
    model = AdaptSERModel(config)
    model.eval()

    B = 2
    T = 16000  # 1 second
    wavs = torch.randn(B, T)

    with torch.no_grad():
        emo_logits, boundary_probs, spk_logits = model(wavs)

    assert emo_logits.shape == (B, 4)
    assert boundary_probs.ndim == 2
    assert spk_logits is None  # not in eval mode w/ speaker_ids
