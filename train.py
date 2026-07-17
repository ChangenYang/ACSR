#!/usr/bin/env python
"""Train a public paired RGB-X baseline.

Example:
    python train.py --model configs/models/baselines/dual-yolo11-late.yaml \
        --data configs/datasets/m3fd.yaml --epochs 300 --batch 16
"""

import argparse

from ultralytics import YOLOMM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="public baseline YAML or checkpoint .pt")
    parser.add_argument("--data", required=True, help="dataset YAML under configs/datasets")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--optimizer", default="SGD")
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    model = YOLOMM(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        patience=args.patience,
        seed=args.seed,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
