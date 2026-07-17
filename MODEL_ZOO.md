# Model zoo

This public repository provides three conventional paired RGB-X baselines.

| Configuration | Fusion point | Status | Weights |
|---|---|---|---|
| `configs/models/baselines/dual-yolo11-early.yaml` | input | trainable | not bundled |
| `configs/models/baselines/dual-yolo11-mid.yaml` | backbone features | trainable | not bundled |
| `configs/models/baselines/dual-yolo11-late.yaml` | neck outputs | trainable | not bundled |

The configurations are CPU build-tested by `smoke_test.py`. Research-specific
architectures and unpublished checkpoints are not included.
