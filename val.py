#!/usr/bin/env python
"""Validate a trained paired RGB-X baseline with the Ultralytics protocol."""

import argparse

from ultralytics import YOLOMM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="checkpoint .pt")
    parser.add_argument("--data", required=True, help="dataset YAML under configs/datasets")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    model = YOLOMM(args.weights)
    model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
