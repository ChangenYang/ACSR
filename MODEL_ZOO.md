# Model zoo

This public repository provides three conventional paired RGB-X baselines.

| Configuration | Fusion point | Status | Weights |
|---|---|---|---|
| `configs/models/baselines/dual-yolo11-early.yaml` | input | trainable | not bundled |
| `configs/models/baselines/dual-yolo11-mid.yaml` | backbone features | trainable | not bundled |
| `configs/models/baselines/dual-yolo11-late.yaml` | neck outputs | trainable | not bundled |

The configurations are CPU build-tested by `smoke_test.py`. Research-specific
architectures and unpublished checkpoints are not included.

## Post-acceptance core release (in progress)

The accompanying article was officially accepted on **2026-11-24** and
published online on **2026-11-26** in *Information Fusion*, Vol. 141 (2027),
Article 105024 ([DOI](https://doi.org/10.1016/j.inffus.2026.105024),
[50-day free Share Link](https://authors.elsevier.com/a/1oCaQ5a7-H2yIb) valid
until 2027-01-20).

We are currently organizing and verifying the trainable implementations of
DGSP, SMM-Bridge, ASRR/ASRRSelect, the final ACSR-N/S/M configurations, their
framework integration, and verification tests for public release (targeted by
**2026-12-08**, within 14 calendar days after official acceptance).
