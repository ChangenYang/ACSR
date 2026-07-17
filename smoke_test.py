#!/usr/bin/env python
"""Build every public baseline on CPU without requiring data or checkpoints."""

import sys


BASELINES = (
    ("configs/models/baselines/dual-yolo11-early.yaml", 6),
    ("configs/models/baselines/dual-yolo11-mid.yaml", 3),
    ("configs/models/baselines/dual-yolo11-late.yaml", 3),
)


def main() -> int:
    from ultralytics import YOLOMM  # noqa: F401
    from ultralytics.nn.tasks import DetectionModel

    print("[1/2] package import OK")
    for cfg, channels in BASELINES:
        model = DetectionModel(cfg=cfg, ch=channels, nc=6, verbose=False)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        print(f"[2/2] build OK  {cfg}  ({parameters / 1e6:.2f}M parameters)")

    print("SMOKE TEST: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
