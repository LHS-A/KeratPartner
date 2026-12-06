"""Frozen-encoder clinical heads and semantic diagnosis adaptation."""

import torch
from torch import nn
import torch.nn.functional as F
from .alignment import match


class DiagnosticHead(nn.Module):
    def __init__(self, dim=768, text_dim=768, temperature=.07):
        super().__init__()
        self.projection = nn.Linear(dim, text_dim, bias=False)
        self.temperature = temperature

    def forward(self, cls, category_prototypes):
        image = F.normalize(self.projection(cls), dim=-1)
        return match(image, category_prototypes, self.temperature)


class ClinicalHead(nn.Module):
    def __init__(self, vision_dim=768, text_dim=768, outputs=1):
        super().__init__()
        self.linear = nn.Linear(vision_dim + text_dim, outputs)

    def forward(self, cls, semantic):
        return self.linear(torch.cat((cls, semantic), dim=-1))


class SegmentationDecoder(nn.Module):
    """U-Net-style multi-layer skip decoder with semantic channels."""
    def __init__(self, vision_dim=768, text_dim=768, channels=2):
        super().__init__()
        width = vision_dim + text_dim
        self.reduce = nn.Conv2d(width, 256, 1)
        self.stages = nn.ModuleList([nn.Sequential(nn.Conv2d(256 + vision_dim, 256, 3, padding=1),
                                                   nn.BatchNorm2d(256), nn.ReLU(inplace=True)) for _ in range(3)])
        self.output = nn.Conv2d(256, channels, 1)

    def forward(self, patches, semantic, skips):
        batch, tokens, _ = patches.shape
        if tokens != 576 or len(skips) != 3:
            raise ValueError("Expected 24x24 patches and three selected ViT skip layers")
        reshape = lambda x: x.transpose(1, 2).reshape(batch, -1, 24, 24)
        x = self.reduce(reshape(torch.cat([patches, semantic], dim=-1)))
        for layer, skip in zip(self.stages, skips):
            x = layer(torch.cat([x, reshape(skip)], dim=1))
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.output(F.interpolate(x, size=(384, 384), mode="bilinear", align_corners=False))


def segmentation_loss(logits, masks, available):
    losses = []
    for channel in range(logits.shape[1]):
        valid = available[:, channel].bool()
        if not valid.any():
            continue
        output, truth = logits[valid, channel], masks[valid, channel].float()
        prediction = output.sigmoid()
        dice = 1 - ((2 * (prediction * truth).sum((1, 2)) + 1) /
                    (prediction.sum((1, 2)) + truth.sum((1, 2)) + 1)).mean()
        losses.append(dice + F.binary_cross_entropy_with_logits(output, truth))
    return torch.stack(losses).mean() if losses else None
