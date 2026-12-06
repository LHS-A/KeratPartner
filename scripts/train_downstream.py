"""Frozen-encoder diagnosis, clinical regression, or prognosis head training."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from keratpartner.data import load_manifest, load_ccm
from keratpartner.vision import DINOv3Vision
from keratpartner.alignment import SemanticProjection
from keratpartner.text import KeratExpert, DIAGNOSIS_TEMPLATE
from keratpartner.semantics import semantic_prototype
from keratpartner.downstream import DiagnosticHead, ClinicalHead
from keratpartner.training import freeze_backbone, save_checkpoint
from keratpartner.evaluation import aggregate_patients, macro_auc, rmse


REGRESSION = ("TBUT", "CFS", "SIT", "OSDI", "HbA1c")
SHORT = ("TBUT_month1", "CFS_month1", "SIT_month1", "OSDI_month1")


class ClinicalDataset(Dataset):
    def __init__(self, manifest, targets, split, task, fields, categories):
        self.rows = [r for r in load_manifest(manifest) if r["split"] == split]
        self.targets = targets
        self.task, self.fields, self.categories = task, fields, categories
        self.rows = [r for r in self.rows if r["patient_id"] in targets
                     and all(targets[r["patient_id"]].get(k, "") != "" for k in fields)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        image, _ = load_ccm(r["image_path"])
        record = self.targets[r["patient_id"]]
        if self.task in ("diagnosis", "prognosis"):
            label = int(self.categories.index(record[self.fields[0]]))
        else:
            label = np.array([float(record[k]) for k in self.fields], dtype="float32")
        return torch.from_numpy(image), torch.as_tensor(label), r["patient_id"]


def run(args):
    with open(args.targets, newline="", encoding="utf-8") as stream:
        targets = {r["patient_id"]: r for r in csv.DictReader(stream)}
    categories = args.categories.split(",") if args.categories else []
    fields = {"diagnosis": ("diagnosis",), "regression": REGRESSION,
              "short": SHORT, "prognosis": ("PDE_month6",)}[args.task]
    if args.task == "prognosis":
        categories = ["0", "1"]
    if args.task == "diagnosis" and len(categories) < 2:
        raise ValueError("Provide clinical categories in fixed class order")
    train = ClinicalDataset(args.manifest, targets, "train", args.task, fields, categories)
    valid = ClinicalDataset(args.manifest, targets, "validation", args.task, fields, categories)
    if not train or not valid:
        raise ValueError("Disjoint train and validation patients are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision = DINOv3Vision(args.dinov3_repo, args.vision_weights).to(device)
    vision.load_state_dict(torch.load(args.aligned_vision_weights, map_location="cpu", weights_only=True))
    projection = SemanticProjection().to(device)
    projection.load_state_dict(torch.load(args.projection_weights, map_location="cpu", weights_only=False)["model"])
    text = KeratExpert(args.text_model).to(device)
    text.load_state_dict(torch.load(args.text_weights, map_location="cpu", weights_only=True))
    freeze_backbone(vision, text, projection)
    if args.task == "diagnosis":
        with torch.no_grad():
            vectors = torch.stack([semantic_prototype(text([DIAGNOSIS_TEMPLATE.format(c)])) for c in categories])
        head = DiagnosticHead().to(device)
        head.projection.load_state_dict(projection.global_projection.state_dict())
    else:
        head = ClinicalHead(outputs=len(fields) if args.task in ("regression", "short") else 2).to(device)
        vectors = None
    if args.task in ("regression", "short"):
        train_values = np.array([[float(targets[r["patient_id"]][k]) for k in fields] for r in train.rows])
        mean = torch.tensor(train_values.mean(0), device=device, dtype=torch.float32)
        scale = torch.tensor(train_values.std(0).clip(min=1e-6), device=device, dtype=torch.float32)
    else:
        mean = scale = None
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    best = -float("inf") if args.task in ("diagnosis", "prognosis") else float("inf")
    for epoch in range(50):
        head.train()
        for images, labels, _ in DataLoader(train, batch_size=32, shuffle=True):
            with torch.no_grad():
                cls, patches = vision(images.to(device))
                semantic, _ = projection(cls, patches)
            if args.task == "diagnosis":
                probabilities = head(cls, vectors)
                loss = F.nll_loss(probabilities.clamp_min(1e-12).log(), labels.to(device))
            else:
                output = head(cls, semantic)
                loss = (F.cross_entropy(output, labels.to(device)) if args.task == "prognosis" else
                        F.mse_loss(output, (labels.to(device) - mean) / scale))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
        predictions, truths, patients = [], [], []
        with torch.no_grad():
            for images, labels, ids in DataLoader(valid, batch_size=32):
                cls, patches = vision(images.to(device))
                semantic, _ = projection(cls, patches)
                if args.task == "diagnosis":
                    output = head(cls, vectors)
                elif args.task == "prognosis":
                    output = head(cls, semantic).softmax(-1)
                else:
                    output = head(cls, semantic) * scale + mean
                predictions.extend(output.cpu().numpy())
                truths.extend(labels.numpy())
                patients.extend(ids)
        _, y, estimate = aggregate_patients(patients, predictions, truths)
        score = (macro_auc(y, estimate) if args.task in ("diagnosis", "prognosis")
                 else np.mean([rmse(y[:, i], estimate[:, i]) for i in range(len(fields))]))
        improved = score > best if args.task in ("diagnosis", "prognosis") else score < best
        if improved:
            best = score
            save_checkpoint(args.output, head, optimizer, epoch + 1,
                            dict(task=args.task, fields=fields, categories=categories,
                                 target_mean=mean.tolist() if mean is not None else None,
                                 target_std=scale.tolist() if scale is not None else None))
    print(f"Best patient-level validation metric: {best:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["diagnosis", "regression", "short", "prognosis"])
    parser.add_argument("--categories", default="")
    for flag in ("manifest", "targets", "dinov3_repo", "vision_weights", "aligned_vision_weights", "projection_weights", "text_model", "text_weights", "output"):
        parser.add_argument("--" + flag.replace("_", "-"), required=True)
    run(parser.parse_args())
