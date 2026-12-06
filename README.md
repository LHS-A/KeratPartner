# KeratPartner

Research implementation accompanying **A Vision-Language Foundation Model for Corneal Confocal Microscopy**. The paper introduces healthy-reference global morphology supervision, expert-verified local pathology supervision, a domain text encoder (Kerat-Expert), and a shared soft semantic alignment objective. This repository follows the supplied PDF's definitions and avoids substituting a different vision pretraining method.

## Status

This working implementation is **not yet a complete or experimentally verified reproduction**. The private clinical corpus, expert-reviewed knowledge base, annotations, official DINOv3 checkpoint/configuration and dependencies are not supplied here. See [IMPLEMENTATION_DECISIONS.md](IMPLEMENTATION_DECISIONS.md) for details that the paper does not uniquely specify. The files under `examples/` are fictional format examples, never experimental results.

## Setup

Use Linux and an appropriate CUDA/PyTorch installation for the official DINOv3 training code. Install `requirements.txt`, then `pip install -e .` or set `PYTHONPATH` to the project root. Obtain the official [DINOv3 code and licensed weights](https://github.com/facebookresearch/dinov3) independently. A full paper-scale run needs the 460,309-image training corpus, 5,158 teacher annotations, the 33,588-image healthy reference, expert-reviewed medical concepts, downstream cohorts, and patient-disjoint manifests. No patient data or licensed weights are bundled.

## Inputs

`examples/image_manifest.csv`: one image per row with stable image/patient IDs, train/validation/test split, device and physical field width. Masks are paths to binary nerve PNG or integer-instance cell PNG. A patient's images must remain in a single partition. `examples/clinical_targets.csv`: one row per patient; missing follow-up targets are blank. `examples/concepts.jsonl`: reviewed CUI, medical state, equivalent descriptions and verified relations. `examples/expert_annotations.csv`: region, patient, cluster, attribute, and 0/1/blank expert decision. Local candidates require region coordinates, 24x24 token indices, and cluster similarity. Complete paired-record schemas appear in `examples/global_pairs.jsonl` and `examples/local_pairs.jsonl`.

## Pipeline

Commands below assume the project root is the current directory and real, permissioned input data are supplied.

```bash
python scripts/pretrain_vision.py --dinov3-repo /path/to/dinov3 --official-config /path/to/continuation.yaml --dataset-spec 'ImageNet22k:root=/path/to/ccm:extra=/path/to/metadata' --output runs/vision
python scripts/pretrain_kerat_expert.py --concepts /path/to/reviewed.jsonl --output runs/kerat_expert.pth
python scripts/train_segmentation_teacher.py --manifest /path/to/manifest.csv --dinov3-repo /path/to/dinov3 --vision-weights /path/to/teacher.pth --output runs/segmentation_teacher.pth
python scripts/predict_teacher_masks.py --manifest /path/to/manifest.csv --dinov3-repo /path/to/dinov3 --vision-weights /path/to/teacher.pth --teacher-weights runs/segmentation_teacher.pth --output runs/teacher_masks
python scripts/measure_biomarkers.py --manifest runs/teacher_masks/predicted_manifest.csv --output runs/biomarkers.csv
python scripts/build_global_pairs.py --measurements runs/biomarkers.csv --healthy-patients /path/to/healthy_ids.txt --output runs/global.jsonl
python scripts/discover_local_regions.py --manifest /path/to/manifest.csv --healthy-patients /path/to/bank_ids.txt --calibration-patients /path/to/calibration_ids.txt --dinov3-repo /path/to/dinov3 --vision-weights /path/to/teacher.pth --output runs/regions.csv
python scripts/build_local_pairs.py --regions runs/regions.csv --annotations /path/to/adjudicated_annotations.csv --output runs/local.jsonl
python scripts/train_alignment.py --manifest /path/to/manifest.csv --global-pairs runs/global.jsonl --local-pairs runs/local.jsonl --dinov3-repo /path/to/dinov3 --vision-weights /path/to/teacher.pth --text-model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --text-weights runs/kerat_expert.pth --output runs/alignment
python scripts/train_downstream.py --task diagnosis --categories HC,DED,NCP --manifest /path/to/manifest.csv --targets /path/to/clinical.csv --dinov3-repo /path/to/dinov3 --vision-weights /path/to/official_vitb16.pth --aligned-vision-weights runs/alignment/vision_stage2.pth --projection-weights runs/alignment/stage2_epoch20.pth --text-model microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext --text-weights runs/kerat_expert.pth --output runs/ncp_head.pth
```

Use `--task regression`, `--task short`, or `--task prognosis` for continuous measurements, one-month outcomes, or six-month PDE. The `keratpartner` package also exposes patient-level aggregation, confidence intervals, permutation tests, five-fold splits, retrieval metrics, partial correlation, cross-fitting, and few-shot logistic regression.

## Verification

`python -m compileall -q keratpartner scripts tests` checks syntax. With dependencies installed, `python -m pytest -q` checks equations, masking, leave-patient-out propagation, gradients, stage freezing, and patient-level inference. Functional tests using fictional inputs cannot establish agreement with clinical results in the paper.

## Citation

Li H, Li W, Xie J, et al. *A Vision-Language Foundation Model for Corneal Confocal Microscopy*. Advanced Science manuscript supplied with this task. Add the final DOI and release citation when available.

