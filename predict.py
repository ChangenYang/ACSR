#!/usr/bin/env python
"""Run paired RGB+X inference with a trained dual-branch detector.

Example:
    python predict.py --weights runs/train/exp/weights/best.pt \
        --rgb path/to/rgb.jpg --x path/to/ir.jpg
"""
import argparse

from ultralytics import YOLOMM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="checkpoint .pt")
    parser.add_argument("--rgb", required=True, help="RGB image / directory")
    parser.add_argument("--x", required=True, help="X-modality image / directory (IR, depth, ...)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    model = YOLOMM(args.weights)
    model.predict(
        source=[args.rgb, args.x],
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        save=True,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
