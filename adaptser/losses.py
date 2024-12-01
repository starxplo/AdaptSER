"""Loss functions for AdaptSER training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def boundary_regularization_loss(boundary_probs, target_density: float = 0.1):
    """
    Encourage a reasonable number of boundaries (not too many, not too few).

    target_density: fraction of frames that should be boundaries.
    Default ~0.1 means ~1 boundary per 200ms at 20ms frame rate.
    """
    mean_prob = boundary_probs.mean()
    return (mean_prob - target_density) ** 2


def boundary_smoothness_loss(boundary_probs):
    """Penalize jittery boundary predictions — adjacent frames should be correlated."""
    diff = boundary_probs[:, 1:] - boundary_probs[:, :-1]
    return (diff ** 2).mean()


class AdaptSERLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.emotion_loss = nn.CrossEntropyLoss()
        self.speaker_loss = nn.CrossEntropyLoss()

        self.boundary_weight = config.training.boundary_loss_weight
        self.adv_weight = config.model.adv_loss_weight

    def forward(
        self,
        emotion_logits,
        emotion_labels,
        boundary_probs,
        speaker_logits=None,
        speaker_labels=None,
    ):
        # Primary: emotion classification loss
        emo_loss = self.emotion_loss(emotion_logits, emotion_labels)

        # Boundary regularization: don't predict too many or too few boundaries
        b_density = boundary_regularization_loss(boundary_probs)
        b_smooth = boundary_smoothness_loss(boundary_probs)
        boundary_loss = b_density + 0.5 * b_smooth

        # Adversarial speaker loss
        adv_loss = torch.tensor(0.0, device=emotion_logits.device)
        if speaker_logits is not None and speaker_labels is not None:
            adv_loss = self.speaker_loss(speaker_logits, speaker_labels)

        total = (
            emo_loss
            + self.boundary_weight * boundary_loss
            + self.adv_weight * adv_loss
        )

        return total, {
            "emo": emo_loss.item(),
            "boundary": boundary_loss.item(),
            "adv": adv_loss.item(),
        }
