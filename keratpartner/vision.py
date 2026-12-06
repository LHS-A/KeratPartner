"""Official DINOv3 ViT-B/16 adapter; no replacement self-supervised objective."""

from pathlib import Path
import torch
from torch import nn


class DINOv3Vision(nn.Module):
    def __init__(self, repo: str, weights: str):
        super().__init__()
        if not Path(repo).is_dir() or not Path(weights).is_file():
            raise FileNotFoundError("Provide local official DINOv3 repository and licensed ViT-B/16 checkpoint")
        self.backbone = torch.hub.load(repo, "dinov3_vitb16", source="local", weights=weights)

    @property
    def blocks(self):
        return self.backbone.blocks

    def forward(self, images):
        if images.shape[-2:] != (384, 384) or images.shape[1] != 3:
            raise ValueError("DINOv3 input must be [batch, 3, 384, 384]")
        features = self.backbone.forward_features(images)
        cls = features["x_norm_clstoken"]
        patches = features["x_norm_patchtokens"]
        if patches.shape[1:] != (576, 768):
            raise RuntimeError("Expected 24x24 ViT-B/16 patches of width 768")
        return cls, patches

    def forward_with_skips(self, images, indices=(2, 5, 8)):
        """Extract intermediate patch tokens for the U-Net-style decoder."""
        collected, hooks = {}, []
        for index in indices:
            hooks.append(self.blocks[index].register_forward_hook(
                lambda module, inputs, output, index=index: collected.__setitem__(index, output)))
        try:
            cls, patches = self.forward(images)
        finally:
            for hook in hooks:
                hook.remove()
        skips = [collected[index][:, -576:, :] for index in indices]
        return cls, patches, skips


def official_pretraining_command(repo, config, output, dataset_spec, overrides=()):
    """Launch arguments for original DINOv3 student/teacher, not a reimplementation.

    The official config must specify ViT-B/16, 384 input, 50 epochs, global
    batch 256, peak LR 1e-5 and load the official starting checkpoint.
    Its config schema and exact continuation checkpoint are external inputs.
    """
    return ["python", "-m", "dinov3.run.submit", "dinov3/train/train.py",
            "--config-file", str(config), "--output-dir", str(output),
            f"train.dataset_path={dataset_spec}", *overrides]
