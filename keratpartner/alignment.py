"""Equations (6)-(9): global and region-level soft semantic alignment."""

import torch
from torch import nn
import torch.nn.functional as F


class SemanticProjection(nn.Module):
    def __init__(self, vision_dim=768, text_dim=768):
        super().__init__()
        self.global_projection = nn.Linear(vision_dim, text_dim, bias=False)
        self.local_projection = nn.Linear(vision_dim, text_dim, bias=False)

    def forward(self, cls, patches):
        return (F.normalize(self.global_projection(cls), dim=-1),
                F.normalize(self.local_projection(patches), dim=-1))


def match(visual: torch.Tensor, prototypes: torch.Tensor, temperature=.07):
    """Eq. (7), normalized within the states of one attribute only."""
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return torch.softmax(visual @ prototypes.T / temperature, dim=-1)


def region_match(patches: torch.Tensor, token_indices: torch.Tensor,
                 prototypes: torch.Tensor, temperature=.07):
    """Eq. (8): token softmax BEFORE averaging over the region."""
    if token_indices.numel() == 0:
        raise ValueError("Region has no spatial tokens")
    return match(patches[token_indices], prototypes, temperature).mean(dim=0)


def soft_cross_entropy(prediction: torch.Tensor, target: torch.Tensor,
                       valid: torch.Tensor | None = None):
    """Eq. (9): mean over valid image-biomarker or region-attribute pairs."""
    if valid is None:
        valid = torch.ones(target.shape[:-1], device=target.device, dtype=torch.bool)
    if not bool(valid.any()):
        return None
    if not torch.allclose(target[valid].sum(-1), torch.ones_like(target[valid].sum(-1)), atol=1e-5):
        raise ValueError("Semantic weights must sum to one")
    return -(target[valid] * prediction[valid].clamp_min(1e-12).log()).sum(-1).mean()


def unified_loss(global_loss, local_loss):
    """Eq. (9): equal weight per valid objective, not per corpus item."""
    available = [v for v in (global_loss, local_loss) if v is not None]
    if not available:
        raise ValueError("Batch contains no valid supervision")
    return torch.stack(available).mean()


def configure_alignment_stage(vision: nn.Module, projection: SemanticProjection,
                              text: nn.Module, stage: int):
    for p in text.parameters():
        p.requires_grad_(False)
    for p in vision.parameters():
        p.requires_grad_(False)
    for p in projection.parameters():
        p.requires_grad_(True)
    if stage == 2:
        blocks = getattr(vision, "blocks", None)
        if blocks is None or len(blocks) < 4:
            raise ValueError("Official ViT must expose at least four Transformer blocks")
        for block in blocks[-4:]:
            for p in block.parameters():
                p.requires_grad_(True)
    elif stage != 1:
        raise ValueError("Stage must be 1 or 2")


def alignment_optimizer(vision, projection, stage):
    groups = [{"params": list(projection.parameters()), "lr": 1e-4}]
    if stage == 2:
        groups.append({"params": [p for p in vision.parameters() if p.requires_grad], "lr": 1e-5})
    return torch.optim.AdamW(groups)
