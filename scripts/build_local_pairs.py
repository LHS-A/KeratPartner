"""Propagate independently expert-reviewed attributes, preserving missingness."""

import argparse
import csv
import json
from pathlib import Path
from keratpartner.semantics import Annotation, propagate
from keratpartner.text import LOCAL_TEMPLATE
from keratpartner.local_pathology import ATTRIBUTES


def build(regions_path, annotations_path, output):
    with open(regions_path, newline="", encoding="utf-8") as stream:
        regions = list(csv.DictReader(stream))
    with open(annotations_path, newline="", encoding="utf-8") as stream:
        annotations = list(csv.DictReader(stream))
    if not all({"region_id", "patient_id", "cluster", "attribute", "value"}.issubset(row) for row in annotations):
        raise ValueError("Missing expert annotation columns")
    direct = {}
    for a in annotations:
        if a["attribute"] not in ATTRIBUTES:
            raise ValueError("Unrecognized medical attribute")
        value = int(a["value"]) if a["value"] in ("0", "1") else None
        if value is not None:
            direct[(a["region_id"], a["attribute"])] = value
    evidence = [Annotation(a["patient_id"], int(a["cluster"]), a["attribute"],
                           int(a["value"]) if a["value"] in ("0", "1") else None)
                for a in annotations]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(output, "w", encoding="utf-8") as stream:
        for region in regions:
            for attribute in ATTRIBUTES:
                annotated = direct.get((region["region_id"], attribute))
                if annotated is None:
                    target = propagate(evidence, region["patient_id"], int(region["cluster"]),
                                       attribute, float(region["cluster_similarity"]))
                    source = "propagated"
                else:
                    target = [1 - annotated, annotated]
                    source = "direct"
                if target is None:
                    continue
                record = dict(region_id=region["region_id"], image_id=region["image_id"],
                              patient_id=region["patient_id"], cluster=int(region["cluster"]),
                              attribute=attribute, source=source,
                              box_xyxy=[int(region[k]) for k in ("x_min", "y_min", "x_max", "y_max")],
                              token_indices=json.loads(region["token_indices"]),
                              states=[LOCAL_TEMPLATE.format(f"No visible {attribute.lower()}") ,
                                      LOCAL_TEMPLATE.format(attribute)],
                              weights=list(target))
                stream.write(json.dumps(record) + "\n")
                n += 1
    return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(f"Wrote {build(args.regions, args.annotations, args.output)} local targets")
