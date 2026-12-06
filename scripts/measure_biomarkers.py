"""Quantify 12 calibrated image-level biomarkers from teacher mask outputs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from keratpartner.data import load_manifest
from keratpartner.biomarkers import nerve_biomarkers, cell_biomarkers


def run(args):
    rows = load_manifest(args.manifest)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "patient_id", "biomarker", "value", "acquisition"])
        writer.writeheader()
        for r in rows:
            nerve_path, cell_path = r.get("nerve_mask_path"), r.get("cell_instance_path")
            values = {}
            if nerve_path:
                values.update(nerve_biomarkers(np.asarray(Image.open(nerve_path).convert("L")) > 0,
                                               float(r["field_um"])))
            if cell_path:
                # Preserve nonzero integer instance IDs; never collapse instances to binary.
                values.update(cell_biomarkers(np.asarray(Image.open(cell_path)), float(r["field_um"])))
            for biomarker, value in values.items():
                writer.writerow(dict(image_id=r["image_id"], patient_id=r["patient_id"],
                                     biomarker=biomarker, value=value, acquisition=r["device"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
