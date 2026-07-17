#!/usr/bin/env python3
"""Convert SUN RGB-D detection-19 data to this repo's YOLOMM layout."""

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from PIL import Image


SUNRGBD_MARKER = "/SUNRGBD/"


def ensure_clean_dir(path, overwrite):
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"{path} already exists; pass --overwrite to replace it")
        shutil.rmtree(path)
    path.mkdir(parents=True)


def localize_sun_path(path_text, sun_root):
    path_text = str(path_text)
    if SUNRGBD_MARKER in path_text:
        rel = path_text.split(SUNRGBD_MARKER, 1)[1].lstrip("/")
        return sun_root / rel
    if path_text.startswith("SUNRGBD/"):
        return sun_root / path_text.split("SUNRGBD/", 1)[1]
    return Path(path_text)


def split_key(path_text):
    path_text = str(path_text).rstrip("/")
    if SUNRGBD_MARKER in path_text:
        return path_text.split(SUNRGBD_MARKER, 1)[1].rstrip("/")
    if path_text.startswith("SUNRGBD/"):
        return path_text.split("SUNRGBD/", 1)[1].rstrip("/")
    return path_text


def scene_key_from_rgbpath(path_text):
    key = split_key(path_text)
    parts = key.split("/")
    if len(parts) >= 3 and parts[-2] == "image":
        return "/".join(parts[:-2]).rstrip("/")
    return key.rstrip("/")


def link_or_copy(src, dst, copy):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def depth_to_rgb8(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    depth = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise ValueError(f"failed to read depth image: {src}")
    if depth.ndim == 3:
        depth = cv2.cvtColor(depth, cv2.COLOR_BGR2GRAY)
    depth = depth.astype(np.float32)
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
        if hi <= lo:
            lo, hi = float(valid.min()), float(valid.max())
        if hi <= lo:
            vis = np.zeros(depth.shape, dtype=np.uint8)
        else:
            vis = np.clip((depth - lo) / (hi - lo), 0, 1)
            vis = (vis * 255.0).astype(np.uint8)
    else:
        vis = np.zeros(depth.shape, dtype=np.uint8)
    cv2.imwrite(str(dst), cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR))


def yolo_lines(boxes, class_map, width, height):
    lines = []
    ignored = Counter()
    for box_obj in np.atleast_1d(boxes):
        name = str(getattr(box_obj, "classname", "")).strip()
        if name not in class_map:
            ignored[name or "<missing_class>"] += 1
            continue
        bb = np.asarray(getattr(box_obj, "gtBb2D"), dtype=np.float64).reshape(-1)
        if bb.size != 4:
            ignored[f"{name}:bad_box"] += 1
            continue
        x1, y1, bw, bh = bb.tolist()
        x2, y2 = x1 + bw, y1 + bh
        x1 = max(0.0, min(float(width), x1))
        y1 = max(0.0, min(float(height), y1))
        x2 = max(0.0, min(float(width), x2))
        y2 = max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            ignored[f"{name}:invalid_box"] += 1
            continue
        xc = ((x1 + x2) / 2.0) / float(width)
        yc = ((y1 + y2) / 2.0) / float(height)
        ww = (x2 - x1) / float(width)
        hh = (y2 - y1) / float(height)
        lines.append(f"{class_map[name]} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}")
    return lines, ignored


def write_yaml(out_root, yaml_path, names):
    lines = [
        "# SUN RGB-D detection-19 converted for YOLOMM (RGB + depth)",
        f"path: {out_root}",
        "train: images/train",
        "val: images/val",
        "",
        "modality:",
        "  rgb: images",
        "  depth: depth",
        "",
        "modality_used:",
        "  - rgb",
        "  - depth",
        "",
        "x_modality: depth",
        "x_modality_dir: depth",
        "Xch: 3",
        "",
        "names:",
    ]
    lines.extend(f"  {i}: {name}" for i, name in enumerate(names))
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sun-dir", type=Path, default=Path("datasets/SUN_RGBD_raw"))
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-rgb", action="store_true")
    parser.add_argument("--max-samples", type=int, default=0, help="debug limit per split; 0 means all")
    args = parser.parse_args()

    sun_dir = args.sun_dir.resolve()
    sun_root = sun_dir / "SUNRGBD"
    toolbox = sun_dir / "SUNRGBDtoolbox"
    out_root = args.out_root.resolve()
    ensure_clean_dir(out_root, args.overwrite)

    det_names = [str(x) for x in sio.loadmat(toolbox / "Metadata" / "dection19list.mat", squeeze_me=True)["dection19list"]]
    class_map = {name: i for i, name in enumerate(det_names)}
    splits_mat = sio.loadmat(toolbox / "traintestSUNRGBD" / "allsplit.mat", squeeze_me=True, struct_as_record=False)
    split_sets = {
        "train": {split_key(p) for p in np.atleast_1d(splits_mat["alltrain"])},
        "val": {split_key(p) for p in np.atleast_1d(splits_mat["alltest"])},
    }
    meta = sio.loadmat(sun_dir / "SUNRGBDMeta2DBB_v2.mat", squeeze_me=True, struct_as_record=False)["SUNRGBDMeta2DBB"]

    stats = {
        "train": Counter(),
        "val": Counter(),
        "skipped": Counter(),
        "ignored": Counter(),
        "objects": Counter(),
    }
    seen = Counter()

    for idx, item in enumerate(meta):
        seq = scene_key_from_rgbpath(getattr(item, "rgbpath", getattr(item, "sequenceName", "")))
        split = "train" if seq in split_sets["train"] else "val" if seq in split_sets["val"] else None
        if split is None:
            stats["skipped"]["not_in_split"] += 1
            continue
        if args.max_samples and seen[split] >= args.max_samples:
            continue

        rgb_src = localize_sun_path(getattr(item, "rgbpath"), sun_root)
        depth_src = localize_sun_path(getattr(item, "depthpath"), sun_root)
        if not rgb_src.exists() or not depth_src.exists():
            stats["skipped"]["missing_file"] += 1
            continue
        with Image.open(rgb_src) as im:
            width, height = im.size

        stem = f"SUNRGBD_{idx + 1:06d}"
        rgb_dst = out_root / "images" / split / f"{stem}.jpg"
        depth_dst = out_root / "depth" / split / f"{stem}.png"
        label_dst = out_root / "labels" / split / f"{stem}.txt"

        link_or_copy(rgb_src, rgb_dst, args.copy_rgb)
        depth_to_rgb8(depth_src, depth_dst)
        lines, ignored = yolo_lines(getattr(item, "groundtruth2DBB"), class_map, width, height)
        label_dst.parent.mkdir(parents=True, exist_ok=True)
        label_dst.write_text(("\n".join(lines) + "\n") if lines else "")

        seen[split] += 1
        stats[split]["images"] += 1
        stats[split]["labels"] += 1
        stats[split]["empty_labels"] += 0 if lines else 1
        stats[split]["objects"] += len(lines)
        stats["ignored"].update(ignored)
        for line in lines:
            stats["objects"][det_names[int(line.split()[0])]] += 1

        if (seen[split] % 500) == 0:
            print(f"{split}: converted {seen[split]} images")

    write_yaml(out_root, args.yaml, det_names)
    print(f"out_root: {out_root}")
    print(f"yaml: {args.yaml}")
    for split in ("train", "val"):
        print(
            f"{split}: images={stats[split]['images']} labels={stats[split]['labels']} "
            f"objects={stats[split]['objects']} empty_labels={stats[split]['empty_labels']}"
        )
    print(f"skipped={dict(stats['skipped'])}")
    print(f"ignored_top20={stats['ignored'].most_common(20)}")
    print(f"class_counts={dict(stats['objects'])}")


if __name__ == "__main__":
    main()
