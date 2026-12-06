"""Train Equations (5)-(9) with a fixed text semantic reference."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from keratpartner.data import load_manifest, load_ccm
from keratpartner.text import KeratExpert
from keratpartner.vision import DINOv3Vision
from keratpartner.semantics import semantic_prototype
from keratpartner.alignment import (SemanticProjection,
                                    configure_alignment_stage, alignment_optimizer,
                                    match, region_match, soft_cross_entropy, unified_loss)
from keratpartner.training import save_checkpoint


class PairDataset(Dataset):
    def __init__(self, pairs, images, local=False):
        self.rows = [json.loads(row) for row in Path(pairs).read_text(encoding="utf-8").splitlines() if row.strip()]
        self.images, self.local = images, local
        for row in self.rows:
            if row["image_id"] not in images:
                raise ValueError(f"Missing image ID: {row['image_id']}")
            if local and (not row.get("token_indices") or not row.get("box_xyxy")):
                raise ValueError("Local supervision requires token indices and coordinates")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image, _ = load_ccm(self.images[row["image_id"]]["image_path"])
        return torch.from_numpy(image), row


def prototypes(text, rows, device):
    """Encode all equivalent descriptions of each attribute-state once."""
    by_attribute = defaultdict(dict)
    for row in rows:
        key = row.get("biomarker", row.get("attribute"))
        for index, description in enumerate(row["states"]):
            by_attribute[key].setdefault(index, set()).add(description)
    with torch.no_grad():
        result = {}
        for key, states in by_attribute.items():
            vectors = []
            for i in sorted(states):
                descriptions = sorted(states[i])
                vectors.append(semantic_prototype(text(descriptions).to(device)))
            result[key] = torch.stack(vectors).detach()
    return result


def iterate_batch(vision, projection, batch, state_vectors, local, device):
    images, rows = batch
    cls, spatial = vision(images.to(device))
    global_z, local_z = projection(cls, spatial)
    losses = []
    for index, row in enumerate(rows):
        key = row.get("biomarker", row.get("attribute"))
        target = torch.as_tensor(row["weights"], device=device, dtype=global_z.dtype)[None]
        if local:
            indices = torch.tensor(row["token_indices"], device=device, dtype=torch.long)
            distribution = region_match(local_z[index], indices, state_vectors[key])[None]
        else:
            distribution = match(global_z[index:index + 1], state_vectors[key])
        losses.append(soft_cross_entropy(distribution, target))
    return torch.stack(losses).mean()


def collate(rows):
    return torch.stack([item[0] for item in rows]), [item[1] for item in rows]


def repeating(loader):
    while True:
        yield from loader


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_rows = load_manifest(args.manifest)
    images = {r["image_id"]: r for r in image_rows if r["split"] == "train"}
    global_data, local_data = PairDataset(args.global_pairs, images), PairDataset(args.local_pairs, images, True)
    global_loader = DataLoader(global_data, batch_size=32, shuffle=True, collate_fn=collate)
    local_loader = DataLoader(local_data, batch_size=32, shuffle=True, collate_fn=collate)
    vision = DINOv3Vision(args.dinov3_repo, args.vision_weights).to(device)
    text = KeratExpert(args.text_model).to(device)
    text.load_state_dict(torch.load(args.text_weights, map_location="cpu", weights_only=True))
    semantic = prototypes(text, global_data.rows + local_data.rows, device)
    projection = SemanticProjection(768, next(iter(semantic.values())).shape[-1]).to(device)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for stage, epochs in ((1, 5), (2, 20)):
        configure_alignment_stage(vision, projection, text, stage)
        optimizer = alignment_optimizer(vision, projection, stage)
        for epoch in range(epochs):
            vision.train(stage == 2)
            projection.train()
            # Epoch length covers the larger corpus; shorter corpus cycles.
            streams = [repeating(global_loader), repeating(local_loader)]
            for _ in range(max(len(global_loader), len(local_loader))):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    global_loss = iterate_batch(vision, projection, next(streams[0]), semantic, False, device)
                    local_loss = iterate_batch(vision, projection, next(streams[1]), semantic, True, device)
                    loss = unified_loss(global_loss, local_loss)
                loss.backward()
                optimizer.step()
            save_checkpoint(Path(args.output) / f"stage{stage}_epoch{epoch + 1}.pth",
                            projection, optimizer, epoch + 1, vars(args))
        torch.save(vision.state_dict(), Path(args.output) / f"vision_stage{stage}.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("manifest", "global_pairs", "local_pairs", "dinov3_repo", "vision_weights",
                 "text_model", "text_weights", "output"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    run(parser.parse_args())
