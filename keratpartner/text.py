"""Kerat-Expert text encoder and UMLS/expert-reviewed knowledge interfaces."""

import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


GLOBAL_TEMPLATE = "A corneal confocal microscopy image. Global observations indicate {}."
LOCAL_TEMPLATE = "A corneal confocal microscopy image. Local observations indicate {}."
DIAGNOSIS_TEMPLATE = "A corneal confocal microscopy image of {}."


def read_concepts(path):
    """JSONL: CUI, state, synonyms, definition, and verified relations."""
    records = [json.loads(row) for row in Path(path).read_text(encoding="utf-8").splitlines() if row.strip()]
    for record in records:
        if not all(record.get(key) for key in ("cui", "state", "descriptions")):
            raise ValueError("CUI, state, and expert-reviewed descriptions required")
    return records


def extract_candidates(texts, spacy_model):
    """Candidate entities only: specialist review precedes inclusion."""
    import spacy
    nlp = spacy.load(spacy_model)
    for document in nlp.pipe(texts):
        yield [span.text for span in document.ents]


class KeratExpert(nn.Module):
    def __init__(self, model_name="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

    def forward(self, descriptions):
        batch = self.tokenizer(descriptions, padding=True, truncation=True,
                               max_length=128, return_tensors="pt")
        batch = {key: value.to(next(self.parameters()).device) for key, value in batch.items()}
        hidden = self.encoder(**batch).last_hidden_state
        return F.normalize(hidden[:, 0], dim=-1)


def concept_masks(records):
    """Positive iff same CUI AND compatible morphological state."""
    keys = [(row["cui"], row["state"]) for row in records]
    n = len(keys)
    positive = torch.tensor([[i != j and keys[i] == keys[j] for j in range(n)] for i in range(n)])
    negative = torch.tensor([[i != j and keys[i] != keys[j] for j in range(n)] for i in range(n)])
    return positive, negative
