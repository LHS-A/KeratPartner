"""Healthy-memory anomaly discovery and patient-balanced region clustering."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from keratpartner.data import load_manifest, load_ccm
from keratpartner.vision import DINOv3Vision
from keratpartner.local_pathology import (normal_memory, anomaly_scores, candidate_regions,
                                          region_feature, spherical_clusters, assign_cluster)


def features(model, path, device):
    image, _ = load_ccm(path)
    with torch.no_grad():
        _, patches = model(torch.from_numpy(image)[None].to(device))
    return patches[0].detach().cpu().numpy()


def run(args):
    rows = [r for r in load_manifest(args.manifest) if r["split"] == "train"]
    healthy = set(Path(args.healthy_patients).read_text(encoding="utf-8").splitlines())
    calibration = set(Path(args.calibration_patients).read_text(encoding="utf-8").splitlines())
    if healthy & calibration or not healthy or not calibration:
        raise ValueError("Healthy bank and calibration patients must be disjoint and nonempty")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision = DINOv3Vision(args.dinov3_repo, args.vision_weights).to(device).eval()
    cache = {r["image_id"]: features(vision, r["image_path"], device) for r in rows}
    memory = normal_memory([(r["patient_id"], cache[r["image_id"]]) for r in rows
                            if r["patient_id"] in healthy], per_patient=args.memory_per_patient)
    calibration_scores = {}
    for r in rows:
        if r["patient_id"] in calibration:
            calibration_scores.setdefault(r["patient_id"], []).extend(anomaly_scores(cache[r["image_id"]], memory))
    # Equal patient weight: sample the same number of calibration scores per patient.
    rng = np.random.default_rng(args.seed)
    width = min(len(v) for v in calibration_scores.values())
    scores = np.concatenate([rng.choice(v, width, replace=False) for v in calibration_scores.values()])
    threshold = float(np.quantile(scores, .95))
    regions = []
    for r in rows:
        if r["patient_id"] in healthy:
            continue
        patches = cache[r["image_id"]]
        for tokens in candidate_regions(anomaly_scores(patches, memory).reshape(24, 24), threshold):
            feature = region_feature(patches, tokens)
            ys, xs = np.divmod(tokens, 24)
            regions.append(dict(image_id=r["image_id"], patient_id=r["patient_id"],
                                token_indices=tokens.tolist(), feature=feature,
                                x_min=int(xs.min() * 16), y_min=int(ys.min() * 16),
                                x_max=int((xs.max() + 1) * 16), y_max=int((ys.max() + 1) * 16)))
    centers = spherical_clusters([(r["patient_id"], r["feature"]) for r in regions], seed=args.seed)
    for i, region in enumerate(regions):
        index, similarity = assign_cluster(region["feature"], centers)
        region.update(region_id=f"region_{i:08d}", cluster=index, cluster_similarity=similarity)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ("region_id", "image_id", "patient_id", "cluster", "cluster_similarity",
               "token_indices", "x_min", "y_min", "x_max", "y_max")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for region in regions:
            writer.writerow({k: json.dumps(region[k]) if k == "token_indices" else region[k] for k in columns})
    np.save(output.with_suffix(".centers.npy"), centers)
    print(f"Anomaly threshold {threshold:.6g}; exported {len(regions)} candidates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("manifest", "healthy_patients", "calibration_patients", "dinov3_repo", "vision_weights", "output"):
        parser.add_argument("--" + flag.replace("_", "-"), required=True)
    parser.add_argument("--memory-per-patient", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())
