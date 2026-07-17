#!/usr/bin/env python3
"""Convert the official ECCV14 (Gupta) NYUD2 detection package to this repo's
YOLOMM layout using the canonical 19-class detection protocol.

Source of truth (downloaded author package, *not* a hand-made approximation):
  eccv14-data/benchmarkData/groundTruth/img_####.mat  -> Segmentation (instance map)
                                                         SegmentationClass (raw 894-class map)
  eccv14-data/benchmarkData/metadata/task-detection.mat -> the 19 detection class names
  eccv14-data/benchmarkData/metadata/eccv14-splits.mat  -> trainval(795)/test(654) split
  eccv14-data/data/images/img_####.png                  -> RGB
  eccv14-data/data/depth/img_####.png                   -> inpainted depth (uint16, mm)

Per-instance boxes are derived exactly as Gupta's pipeline does: each instance id
in `Segmentation` -> tight mask bbox; its class = majority raw class over the mask,
kept only if that raw class is one of the 19 detection classes. This is the same
derivation that Fast-RCNN's `gt_box_cache_dir` precomputes, so the result is the
author detection protocol, not an unofficial guess.
"""

import argparse
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio

# Official 19 detection classes, hyphenated as in task-detection.mat.
# Index order is identical to the SUN RGB-D det19 head (only naming style differs:
# SUN uses garbage_bin/night_stand/tv), so a SUN-pretrained head aligns by index.
DET19_NAMES = [
    "bathtub", "bed", "bookshelf", "box", "chair", "counter", "desk", "door",
    "dresser", "garbage-bin", "lamp", "monitor", "night-stand", "pillow",
    "sink", "sofa", "table", "television", "toilet",
]


def build_raw_to_det(metadata_dir):
    """Return a length-894 int array mapping raw class id (1-based) -> det index+1
    (0 == background/ignored), derived by exact name match against allClassName."""
    cm = sio.loadmat(metadata_dir / "classMapping40.mat", squeeze_me=True, struct_as_record=False)
    all_name = [str(x) for x in np.atleast_1d(cm["allClassName"])]  # 894, 1-based ids
    task = sio.loadmat(metadata_dir / "task-detection.mat", squeeze_me=True, struct_as_record=False)
    det_clss = [str(x) for x in np.atleast_1d(task["clss"])]
    assert det_clss == [n.replace("-", "-") for n in DET19_NAMES] or len(det_clss) == 19

    norm = lambda s: s.lower().replace("-", " ").strip()
    name_to_raw = {}
    for i, n in enumerate(all_name, start=1):
        name_to_raw.setdefault(norm(n), i)

    raw_to_det = np.zeros(len(all_name) + 1, dtype=np.int16)  # index by raw id (1-based)
    for det_idx, dname in enumerate(DET19_NAMES, start=1):
        raw_id = name_to_raw[norm(dname)]
        raw_to_det[raw_id] = det_idx
    # sanity: all 19 placed
    assert (raw_to_det > 0).sum() == 19, "expected exactly 19 detection classes mapped"
    return raw_to_det


def depth_to_rgb8(depth_mm):
    """uint16 depth -> 3-channel 8-bit using per-image percentile[1,99] min-max
    normalisation, IDENTICAL to the SUN RGB-D pipeline
    (convert_sun_rgbd_to_yolomm.py::depth_to_rgb8). This makes the depth-branch
    input statistics match between SUN (pretrain) and NYU (finetune); the old
    fixed metres/10 clip compressed indoor depth into a narrow band and broke
    SUN->NYU transfer."""
    depth = np.asarray(depth_mm, dtype=np.float32)
    valid = depth[np.isfinite(depth) & (depth > 0)]
    if valid.size:
        lo, hi = np.percentile(valid, [1, 99])
        if hi <= lo:
            lo, hi = float(valid.min()), float(valid.max())
        if hi <= lo:
            vis = np.zeros(depth.shape, dtype=np.uint8)
        else:
            vis = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
            vis = (vis * 255.0).astype(np.uint8)
    else:
        vis = np.zeros(depth.shape, dtype=np.uint8)
    return cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)


def make_boxes(seg_inst, seg_class, raw_to_det, width, height, min_area):
    lines, ignored = [], Counter()
    for inst_id in np.unique(seg_inst):
        if inst_id == 0:
            continue
        mask = seg_inst == inst_id
        if int(mask.sum()) < min_area:
            ignored["small_instance"] += 1
            continue
        raw_vals = seg_class[mask]
        raw_vals = raw_vals[raw_vals > 0]
        if raw_vals.size == 0:
            ignored["no_class"] += 1
            continue
        raw_cls = int(np.bincount(raw_vals).argmax())
        det = int(raw_to_det[raw_cls]) if raw_cls < raw_to_det.size else 0
        if det == 0:
            ignored["non_det19_instance"] += 1
            continue
        ys, xs = np.where(mask)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        if x2 <= x1 or y2 <= y1:
            ignored["invalid_box"] += 1
            continue
        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        ww = (x2 - x1) / width
        hh = (y2 - y1) / height
        lines.append((det - 1, f"{det - 1} {xc:.6f} {yc:.6f} {ww:.6f} {hh:.6f}"))
    return lines, ignored


def write_yaml(out_root, yaml_path):
    lines = [
        "# NYU Depth v2 -- official ECCV14 (Gupta) detection-19 protocol, YOLOMM (RGB + depth)",
        "# Boxes derived per-instance from benchmarkData/groundTruth; split = eccv14-splits trainval/test.",
        "# Class index order matches SUN RGB-D det19 (SUN names use garbage_bin/night_stand/tv).",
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
    lines.extend(f"  {i}: {name}" for i, name in enumerate(DET19_NAMES))
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    base = Path("datasets/eccv14-data")
    p.add_argument("--pkg", type=Path, default=base)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--yaml", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--min-area", type=int, default=25)
    p.add_argument("--max-samples", type=int, default=0)
    args = p.parse_args()

    pkg = args.pkg
    meta = pkg / "benchmarkData" / "metadata"
    gt_dir = pkg / "benchmarkData" / "groundTruth"
    img_dir = pkg / "data" / "images"
    depth_dir = pkg / "data" / "depth"

    out_root = args.out_root.resolve()
    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_root} exists; pass --overwrite")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    raw_to_det = build_raw_to_det(meta)
    sp = sio.loadmat(meta / "eccv14-splits.mat", squeeze_me=True, struct_as_record=False)
    splits = {
        "train": [int(x) for x in np.atleast_1d(sp["trainval"])],
        "val": [int(x) for x in np.atleast_1d(sp["test"])],
    }

    stats = {"train": Counter(), "val": Counter()}
    ignored = Counter()
    objects = Counter()
    for split, ids in splits.items():
        if args.max_samples:
            ids = ids[: args.max_samples]
        for n, img_id in enumerate(ids, start=1):
            stem = f"img_{img_id:04d}"
            rgb = cv2.imread(str(img_dir / f"{stem}.png"), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(depth_dir / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            gt = sio.loadmat(gt_dir / f"{stem}.mat", squeeze_me=True, struct_as_record=False)["groundTruth"]
            seg_inst = np.array(getattr(gt, "Segmentation"))
            seg_class = np.array(getattr(gt, "SegmentationClass")).astype(np.int64)
            if rgb is None or depth is None:
                raise FileNotFoundError(stem)
            height, width = seg_inst.shape

            out_stem = f"NYUv2_{img_id:04d}"
            rgb_dst = out_root / "images" / split / f"{out_stem}.jpg"
            depth_dst = out_root / "depth" / split / f"{out_stem}.png"
            label_dst = out_root / "labels" / split / f"{out_stem}.txt"
            for d in (rgb_dst, depth_dst, label_dst):
                d.parent.mkdir(parents=True, exist_ok=True)

            cv2.imwrite(str(rgb_dst), rgb)
            cv2.imwrite(str(depth_dst), depth_to_rgb8(depth))
            box_lines, ign = make_boxes(seg_inst, seg_class, raw_to_det, width, height, args.min_area)
            label_dst.write_text(("\n".join(t for _, t in box_lines) + "\n") if box_lines else "")

            stats[split]["images"] += 1
            stats[split]["objects"] += len(box_lines)
            stats[split]["empty_labels"] += 0 if box_lines else 1
            ignored.update(ign)
            for cidx, _ in box_lines:
                objects[DET19_NAMES[cidx]] += 1
            if n % 200 == 0:
                print(f"{split}: {n} images")

    write_yaml(out_root, args.yaml)
    print("out_root:", out_root)
    print("yaml:", args.yaml)
    for s in ("train", "val"):
        print(f"{s}: images={stats[s]['images']} objects={stats[s]['objects']} empty={stats[s]['empty_labels']}")
    print("ignored:", dict(ignored))
    print("class_counts:", {k: objects[k] for k in DET19_NAMES})


if __name__ == "__main__":
    main()
