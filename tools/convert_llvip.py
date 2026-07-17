from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


CLASS_MAP = {"person": 0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert LLVIP VOC XML annotations into YOLO labels.")
    parser.add_argument("--root", default="datasets/LLVIP", help="LLVIP dataset root.")
    return parser.parse_args()


def voc_box_to_yolo(size: tuple[int, int], box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    width, height = size
    xmin, ymin, xmax, ymax = box
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return x_center, y_center, box_width, box_height


def convert_annotation(xml_path: Path) -> list[str]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")

    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}: {(width, height)}")

    lines: list[str] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        if name not in CLASS_MAP:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = max(0.0, float(bndbox.findtext("xmin", "0")))
        ymin = max(0.0, float(bndbox.findtext("ymin", "0")))
        xmax = min(float(width), float(bndbox.findtext("xmax", "0")))
        ymax = min(float(height), float(bndbox.findtext("ymax", "0")))
        if xmax <= xmin or ymax <= ymin:
            continue

        x_center, y_center, box_width, box_height = voc_box_to_yolo((width, height), (xmin, ymin, xmax, ymax))
        lines.append(
            f"{CLASS_MAP[name]} "
            f"{x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )

    return lines


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.root).resolve()
    annotations_dir = dataset_root / "Annotations"
    visible_root = dataset_root / "visible"
    labels_root = dataset_root / "labels"

    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Missing annotations directory: {annotations_dir}")

    split_stats: dict[str, tuple[int, int]] = {}
    for split in ("train", "test"):
        image_dir = visible_root / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing split directory: {image_dir}")

        label_dir = labels_root / split
        label_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(p for p in image_dir.iterdir() if p.is_file())
        converted = 0
        empty = 0
        for image_path in image_paths:
            xml_path = annotations_dir / f"{image_path.stem}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"Missing annotation for {image_path.name}: {xml_path}")

            lines = convert_annotation(xml_path)
            label_path = label_dir / f"{image_path.stem}.txt"
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            converted += 1
            empty += int(not lines)

        split_stats[split] = (converted, empty)

    print(f"LLVIP labels generated under {labels_root}")
    for split, (converted, empty) in split_stats.items():
        print(f"{split}: converted={converted}, empty={empty}")


if __name__ == "__main__":
    main()
