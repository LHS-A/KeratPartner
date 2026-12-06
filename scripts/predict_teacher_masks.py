"""Export teacher nerve and connected-cell instance masks for quantification."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from keratpartner.data import load_manifest, load_ccm
from keratpartner.vision import DINOv3Vision
from keratpartner.alignment import SemanticProjection
from keratpartner.downstream import SegmentationDecoder


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision = DINOv3Vision(args.dinov3_repo, args.vision_weights).to(device).eval()
    projection = SemanticProjection().to(device).eval()
    projection.load_state_dict(torch.load(str(args.teacher_weights) + ".projection.pth", map_location="cpu", weights_only=True))
    decoder = SegmentationDecoder().to(device).eval()
    decoder.load_state_dict(torch.load(args.teacher_weights, map_location="cpu", weights_only=False)["model"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(args.manifest)
    columns = list(rows[0])
    for field in ("nerve_mask_path", "cell_instance_path"):
        if field not in columns:
            columns.append(field)
    for row in rows:
        image, _ = load_ccm(row["image_path"])
        with torch.no_grad():
            _, patches, skips = vision.forward_with_skips(torch.from_numpy(image)[None].to(device))
            _, semantic = projection(patches.mean(1), patches)
            masks = decoder(patches, semantic, skips).sigmoid()[0].cpu().numpy() >= .5
        nerve = output / f"{row['image_id']}_nerve.png"
        cells = output / f"{row['image_id']}_cells.png"
        Image.fromarray((masks[0] * 255).astype(np.uint8)).save(nerve)
        instances, _ = label(masks[1])
        Image.fromarray(instances.astype(np.uint16)).save(cells)
        row["nerve_mask_path"], row["cell_instance_path"] = str(nerve), str(cells)
    with (output / "predicted_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("manifest", "dinov3_repo", "vision_weights", "teacher_weights", "output"):
        parser.add_argument("--" + flag.replace("_", "-"), required=True)
    run(parser.parse_args())
