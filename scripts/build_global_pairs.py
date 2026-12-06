"""Build global corpus from teacher-derived biomarker CSV and healthy train IDs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from keratpartner.semantics import patient_reference, global_target
from keratpartner.text import GLOBAL_TEMPLATE


def build(measurements, healthy_ids, output):
    healthy = set(Path(healthy_ids).read_text(encoding="utf-8").splitlines())
    with open(measurements, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if not {"image_id", "patient_id", "biomarker", "value", "acquisition"}.issubset(row):
            raise ValueError("Missing measurement columns")
    reference = defaultdict(list)
    for row in rows:
        if row["patient_id"] in healthy and row["value"]:
            reference[(row["biomarker"], row["acquisition"])].append((row["patient_id"], float(row["value"])))
    statistics = {key: patient_reference(values) for key, values in reference.items()}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(output, "w", encoding="utf-8") as handle:
        for row in rows:
            key = row["biomarker"], row["acquisition"]
            if not row["value"] or key not in statistics:
                continue
            value = float(row["value"])
            if not math.isfinite(value):
                continue
            low, high, iqr = statistics[key]
            if iqr <= 0:
                continue
            states = [f"Reduced {key[0]}", f"Within-reference {key[0]}", f"Elevated {key[0]}"]
            record = dict(image_id=row["image_id"], patient_id=row["patient_id"],
                          biomarker=key[0], measurement=value, acquisition=key[1],
                          states=[GLOBAL_TEMPLATE.format(s) for s in states],
                          weights=global_target(value, low, high, iqr).tolist())
            handle.write(json.dumps(record) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", required=True)
    parser.add_argument("--healthy-patients", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(f"Wrote {build(args.measurements, args.healthy_patients, args.output)} global targets")
