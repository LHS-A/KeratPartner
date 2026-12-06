# Methods-to-code audit (current status)

| Manuscript | Implementation | Verification | Remaining condition |
| --- | --- | --- | --- |
| Eq. 1, KE multi-positive loss | `keratpartner/medical_contrastive.py`, `scripts/pretrain_kerat_expert.py` | Syntax only | Reviewed concept/state and relation triplets; hard-negative mining protocol not uniquely specified or fully implemented |
| Eq. 2, healthy global semantic weights | `keratpartner/semantics.py`, `scripts/build_global_pairs.py` | Syntax; tests written, not run | Teacher measurements and original biomarker definitions |
| Eq. 3, nearest-neighbor anomaly | `keratpartner/local_pathology.py`, `scripts/discover_local_regions.py` | Syntax only | Licensed visual checkpoint and independent calibration patients |
| Eq. 4, patient-balanced label propagation | `keratpartner/semantics.py`, `scripts/build_local_pairs.py` | Syntax; tests written, not run | Reviewed direct annotations and adjudication |
| Eqs. 5-9, normalized prototypes and dual soft alignment | `keratpartner/semantics.py`, `keratpartner/alignment.py`, `scripts/train_alignment.py` | Syntax; tests written, not run | Image augmentation synchronization, full runtime validation and official checkpoints |
| DINOv3 continued pretraining | `keratpartner/vision.py`, `scripts/pretrain_vision.py` | Official training entry point only | Official compatible config, continuation checkpoint, data and GPU |
| 12 biomarkers | `keratpartner/biomarkers.py`, `scripts/measure_biomarkers.py` | Syntax only | Main-fiber definition, exact dendrite tracing and teacher predictions |
| Downstream segmentation | `keratpartner/downstream.py`, `scripts/train_segmentation_teacher.py` | Syntax only | Validated skip-layer/decoder choice and held-out Dice evaluation |
| Diagnosis, regression, short/long prognosis | `keratpartner/downstream.py`, `scripts/train_downstream.py` | Syntax only | Full five-fold/external orchestration and real targets |
| Few-shot, retrieval, clinical statistics | `keratpartner/training.py`, `keratpartner/evaluation.py` | Syntax; some tests written, not run | Real cohorts and full subgroup/incremental-value pipelines |
| Ablations KE, GM, LP, SSA | Planned | Not implemented | Exact discrete alignment comparator not disclosed |

**Result:** the current code does not yet provide 100% coverage of disclosed methods.
The environment could not install scientific dependencies because outbound
package downloads were blocked. No forward/backward pass, clinical experiment,
or end-to-end reproduction has been executed. This audit intentionally
separates authored source from validated execution.
