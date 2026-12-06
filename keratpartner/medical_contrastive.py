"""Equation (1): multi-positive medical knowledge contrastive learning."""

import torch
import torch.nn.functional as F


def medical_contrastive_loss(embeddings, positive_mask, negative_mask, temperature=.07):
    """Exclude self; every anchor requires at least one positive and negative."""
    z = F.normalize(embeddings, dim=-1)
    n = z.shape[0]
    eye = torch.eye(n, device=z.device, dtype=torch.bool)
    positive = positive_mask.bool() & ~eye
    negative = negative_mask.bool() & ~eye & ~positive
    if not bool(positive.any(1).all() and negative.any(1).all()):
        raise ValueError("Every anchor needs positive and negative descriptions")
    logits = z @ z.T / temperature
    denominator = torch.logsumexp(logits.masked_fill(~(positive | negative), -torch.inf), dim=1)
    log_probability = logits - denominator[:, None]
    return -((log_probability * positive).sum(1) / positive.sum(1)).mean()
