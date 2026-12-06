"""Train the domain text encoder on expert-reviewed concept/state descriptions."""

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from keratpartner.text import KeratExpert, read_concepts, concept_masks
from keratpartner.medical_contrastive import medical_contrastive_loss


def run(args):
    concepts = read_concepts(args.concepts)
    groups = {}
    for record in concepts:
        groups.setdefault((record["cui"], record["state"]), []).extend(record["descriptions"])
    if len(groups) < 2 or any(len(v) < 2 for v in groups.values()):
        raise ValueError("Each state needs two descriptions and at least two distinct states are required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeratExpert(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    keys = sorted(groups)
    # One training step samples two descriptions per state; negatives include
    # distinct CUIs and distinct states of the same CUI.
    for epoch in range(20):
        model.train()
        for offset in range(0, len(keys), 64):
            chosen = keys[offset:offset + 64]
            if len(chosen) < 2:
                continue
            sample = [description for key in chosen for description in groups[key][:2]]
            rows = [dict(cui=key[0], state=key[1]) for key in chosen for _ in range(2)]
            positive, negative = concept_masks(rows)
            optimizer.zero_grad(set_to_none=True)
            embeddings = model(sample)
            loss = medical_contrastive_loss(embeddings, positive.to(device), negative.to(device))
            loss.backward()
            optimizer.step()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concepts", required=True)
    parser.add_argument("--model", default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
