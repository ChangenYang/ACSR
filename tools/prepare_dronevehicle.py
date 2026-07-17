#!/usr/bin/env python3
"""Prepare DroneVehicle for YOLOMM training.

The official DroneVehicle release stores RGB/IR images and XML annotations in
separate split directories. Images are 840x712 with a 100 px white border; this
script crops them to the official 640x512 content region and converts XML
polygon/bndbox annotations to YOLO horizontal boxes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


CROP_LEFT = 100
CROP_TOP = 100
CROP_RIGHT = 740
CROP_BOTTOM = 612
CROP_W = CROP_RIGHT - CROP_LEFT
CROP_H = CROP_BOTTOM - CROP_TOP

CLASS_MAP = {
    "car": 0,
    "truck": 1,
    "truvk": 1,
    "bus": 2,
    "van": 3,
    "freight car": 4,
    "freight_car": 4,
    "freight-car": 4,
    "freightcar": 4,
    "feright car": 4,
    "feright_car": 4,
    "feright": 4,
}

SPLITS = {
    "train": {
        "rgb": "trainimg",
        "ir": "trainimgr",
        "rgb_label": "trainlabel",
        "ir_label": "trainlabelr",
    },
    "val": {
        "rgb": "valimg",
        "ir": "valimgr",
        "rgb_label": "vallabel",
        "ir_label": "vallabelr",
    },
    "test": {
        "rgb": "testimg",
        "ir": "testimgr",
        "rgb_label": "testlabel",
        "ir_label": "testlabelr",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("datasets/DroneVehicle_raw"),
        help="Directory containing official train/val/test folders.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("datasets/DroneVehicle"),
        help="Output YOLOMM directory.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Remove an existing output directory first.")
    parser.add_argument(
        "--copy-xml",
        action="store_true",
        help="Also copy official XML annotations into xml_rgb/xml_ir for auditing.",
    )
    return parser.parse_args()


def box_from_object(obj: ET.Element) -> tuple[float, float, float, float] | None:
    polygon = obj.find("polygon")
    if polygon is not None:
        xs, ys = [], []
        for idx in range(1, 5):
            x = polygon.findtext(f"x{idx}")
            y = polygon.findtext(f"y{idx}")
            if x is None or y is None:
                return None
            xs.append(float(x))
            ys.append(float(y))
        return min(xs), min(ys), max(xs), max(ys)

    bndbox = obj.find("bndbox")
    if bndbox is not None:
        xmin = bndbox.findtext("xmin")
        ymin = bndbox.findtext("ymin")
        xmax = bndbox.findtext("xmax")
        ymax = bndbox.findtext("ymax")
        if None in {xmin, ymin, xmax, ymax}:
            return None
        return float(xmin), float(ymin), float(xmax), float(ymax)

    return None


def convert_xml(xml_path: Path, label_path: Path, stats: dict) -> None:
    tree = ET.parse(xml_path)
    lines: list[str] = []

    for obj in tree.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        stats["raw_classes"][raw_name] += 1
        if raw_name not in CLASS_MAP:
            stats["skipped_unknown_class"][raw_name] += 1
            continue

        box = box_from_object(obj)
        if box is None:
            stats["skipped_no_box"] += 1
            continue

        x1, y1, x2, y2 = box
        if obj.find("polygon") is not None:
            stats["source_box_types"]["polygon"] += 1
        elif obj.find("bndbox") is not None:
            stats["source_box_types"]["bndbox"] += 1

        x1 -= CROP_LEFT
        x2 -= CROP_LEFT
        y1 -= CROP_TOP
        y2 -= CROP_TOP

        cx1 = min(max(x1, 0.0), float(CROP_W))
        cx2 = min(max(x2, 0.0), float(CROP_W))
        cy1 = min(max(y1, 0.0), float(CROP_H))
        cy2 = min(max(y2, 0.0), float(CROP_H))

        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            stats["clipped_boxes"] += 1

        bw = cx2 - cx1
        bh = cy2 - cy1
        if bw <= 1e-6 or bh <= 1e-6:
            stats["skipped_empty_after_crop"] += 1
            continue

        cls = CLASS_MAP[raw_name]
        xc = (cx1 + cx2) / 2.0 / CROP_W
        yc = (cy1 + cy2) / 2.0 / CROP_H
        ww = bw / CROP_W
        hh = bh / CROP_H
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}")
        stats["kept_objects"] += 1
        stats["classes"][str(cls)] += 1

    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    stats["label_files"] += 1
    if not lines:
        stats["empty_label_files"] += 1


def crop_images(src_dir: Path, dst_dir: Path, stats: dict) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.glob("*.jpg")):
        dst = dst_dir / src.name
        with Image.open(src) as im:
            if im.size != (840, 712):
                stats["unexpected_image_sizes"][f"{im.size[0]}x{im.size[1]}"] += 1
            cropped = im.crop((CROP_LEFT, CROP_TOP, CROP_RIGHT, CROP_BOTTOM))
            cropped.save(dst, quality=95)
        stats["images"] += 1


def prepare_split(raw_root: Path, out_root: Path, split: str, copy_xml: bool) -> dict:
    cfg = SPLITS[split]
    split_raw = raw_root / split
    stats: dict = {
        "images": 0,
        "infrared": 0,
        "label_files": 0,
        "label_ir_files": 0,
        "empty_label_files": 0,
        "empty_label_ir_files": 0,
        "kept_objects": 0,
        "kept_ir_objects": 0,
        "clipped_boxes": 0,
        "clipped_ir_boxes": 0,
        "skipped_no_box": 0,
        "skipped_ir_no_box": 0,
        "skipped_empty_after_crop": 0,
        "skipped_ir_empty_after_crop": 0,
        "raw_classes": Counter(),
        "raw_ir_classes": Counter(),
        "classes": Counter(),
        "classes_ir": Counter(),
        "skipped_unknown_class": Counter(),
        "skipped_ir_unknown_class": Counter(),
        "source_box_types": Counter(),
        "source_ir_box_types": Counter(),
        "unexpected_image_sizes": Counter(),
        "unexpected_ir_image_sizes": Counter(),
        "missing_ir_images": 0,
        "missing_rgb_labels": 0,
        "missing_ir_labels": 0,
    }

    crop_images(split_raw / cfg["rgb"], out_root / "images" / split, stats)
    ir_stats = {"images": 0, "unexpected_image_sizes": stats["unexpected_ir_image_sizes"]}
    crop_images(split_raw / cfg["ir"], out_root / "infrared" / split, ir_stats)
    stats["infrared"] = ir_stats["images"]

    labels_dir = out_root / "labels" / split
    labels_ir_dir = out_root / "labels_ir" / split
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels_ir_dir.mkdir(parents=True, exist_ok=True)

    xml_rgb_dir = split_raw / cfg["rgb_label"]
    xml_ir_dir = split_raw / cfg["ir_label"]
    for xml_path in sorted(xml_rgb_dir.glob("*.xml")):
        convert_xml(xml_path, labels_dir / f"{xml_path.stem}.txt", stats)

    ir_convert_stats = {
        "raw_classes": stats["raw_ir_classes"],
        "classes": stats["classes_ir"],
        "skipped_unknown_class": stats["skipped_ir_unknown_class"],
        "source_box_types": stats["source_ir_box_types"],
        "kept_objects": 0,
        "clipped_boxes": 0,
        "skipped_no_box": 0,
        "skipped_empty_after_crop": 0,
        "label_files": 0,
        "empty_label_files": 0,
    }
    for xml_path in sorted(xml_ir_dir.glob("*.xml")):
        convert_xml(xml_path, labels_ir_dir / f"{xml_path.stem}.txt", ir_convert_stats)
    stats["kept_ir_objects"] = ir_convert_stats["kept_objects"]
    stats["clipped_ir_boxes"] = ir_convert_stats["clipped_boxes"]
    stats["skipped_ir_no_box"] = ir_convert_stats["skipped_no_box"]
    stats["skipped_ir_empty_after_crop"] = ir_convert_stats["skipped_empty_after_crop"]
    stats["label_ir_files"] = ir_convert_stats["label_files"]
    stats["empty_label_ir_files"] = ir_convert_stats["empty_label_files"]

    rgb_names = {p.stem for p in (out_root / "images" / split).glob("*.jpg")}
    ir_names = {p.stem for p in (out_root / "infrared" / split).glob("*.jpg")}
    label_names = {p.stem for p in labels_dir.glob("*.txt")}
    label_ir_names = {p.stem for p in labels_ir_dir.glob("*.txt")}
    stats["missing_ir_images"] = len(rgb_names - ir_names)
    stats["missing_rgb_labels"] = len(rgb_names - label_names)
    stats["missing_ir_labels"] = len(ir_names - label_ir_names)

    if copy_xml:
        xml_out = out_root / "xml_rgb" / split
        xml_ir_out = out_root / "xml_ir" / split
        xml_out.mkdir(parents=True, exist_ok=True)
        xml_ir_out.mkdir(parents=True, exist_ok=True)
        for src in xml_rgb_dir.glob("*.xml"):
            shutil.copy2(src, xml_out / src.name)
        for src in xml_ir_dir.glob("*.xml"):
            shutil.copy2(src, xml_ir_out / src.name)

    return stats


def make_jsonable(value):
    if isinstance(value, Counter):
        return dict(value)
    if isinstance(value, defaultdict):
        return dict(value)
    if isinstance(value, dict):
        return {k: make_jsonable(v) for k, v in value.items()}
    return value


def main() -> None:
    args = parse_args()
    if args.out.exists() and args.overwrite:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    report = {
        "raw": str(args.raw),
        "out": str(args.out),
        "crop": [CROP_LEFT, CROP_TOP, CROP_RIGHT, CROP_BOTTOM],
        "output_size": [CROP_W, CROP_H],
        "class_names": {
            "0": "car",
            "1": "truck",
            "2": "bus",
            "3": "van",
            "4": "freight_car",
        },
        "splits": {},
    }

    for split in SPLITS:
        print(f"[prepare] {split}", flush=True)
        report["splits"][split] = prepare_split(args.raw, args.out, split, args.copy_xml)

    report_path = args.out / "prepare_report.json"
    report_path.write_text(json.dumps(make_jsonable(report), indent=2, sort_keys=True), encoding="utf-8")
    print(f"[done] wrote {report_path}")


if __name__ == "__main__":
    main()
