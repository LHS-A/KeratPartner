"""Train a nerve/cell segmentation teacher on annotated CCM masks."""

import argparse
import torch
from torch.utils.data import Dataset, DataLoader
from keratpartner.vision import DINOv3Vision
from keratpartner.alignment import SemanticProjection
from keratpartner.downstream import SegmentationDecoder, segmentation_loss
from keratpartner.data import load_manifest, load_ccm
from keratpartner.training import save_checkpoint


class StructuralDataset(Dataset):
    def __init__(self, manifest, split):
        self.rows = [r for r in load_manifest(manifest) if r["split"] == split
                     and (r.get("nerve_mask_path") or r.get("cell_instance_path"))]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        image, nerve = load_ccm(r["image_path"], r.get("nerve_mask_path") or None)
        _, cells = load_ccm(r["image_path"], r.get("cell_instance_path") or None)
        import numpy as np
        masks = np.stack([nerve if nerve is not None else np.zeros((384, 384)),
                          cells if cells is not None else np.zeros((384, 384))]).astype("float32")
        available = [bool(r.get("nerve_mask_path")), bool(r.get("cell_instance_path"))]
        return torch.from_numpy(image), torch.from_numpy(masks), torch.tensor(available)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = StructuralDataset(args.manifest, "train")
    if not dataset:
        raise ValueError("No annotated training images")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    vision = DINOv3Vision(args.dinov3_repo, args.vision_weights).to(device)
    projection = SemanticProjection().to(device)
    vision.eval()
    for parameter in vision.parameters():
        parameter.requires_grad_(False)
    decoder = SegmentationDecoder().to(device)
    optimizer = torch.optim.AdamW(list(decoder.parameters()) + list(projection.parameters()), lr=1e-3)
    for epoch in range(50):
        decoder.train()
        projection.train()
        for images, masks, available in loader:
            with torch.no_grad():
                _, patches, skips = vision.forward_with_skips(images.to(device))
            _, semantic = projection(patches.mean(1), patches)
            logits = decoder(patches, semantic, skips)
            loss = segmentation_loss(logits, masks.to(device), available.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        save_checkpoint(args.output, decoder, optimizer, epoch + 1, vars(args))
        torch.save(projection.state_dict(), str(args.output) + ".projection.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("manifest", "dinov3_repo", "vision_weights", "output"):
        parser.add_argument("--" + flag.replace("_", "-"), required=True)
    run(parser.parse_args())
