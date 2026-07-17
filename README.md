<p align="center">
  <img src="docs/assets/acsr-cover-v2.png" alt="ACSR RGB-X detection examples across six public benchmarks" width="100%">
</p>

# ACSR RGB-X Baseline Toolkit

<p align="center">
  <strong>A compact, reproducible toolkit for paired RGB-X object-detection baselines</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Ultralytics-8.3.163-7B68EE" alt="Ultralytics 8.3.163">
  <img src="https://img.shields.io/badge/License-AGPL--3.0-2E8B57" alt="AGPL-3.0 license">
</p>

## Scope

This repository contains a public baseline toolkit for paired visible and
complementary-modality object detection. It provides:

- trainable early-, middle-, and late-fusion YOLO11 baselines;
- paired RGB-X training, validation, prediction, and COCO evaluation;
- dataset configurations for six public benchmarks;
- dataset conversion and preparation utilities.

Research-specific model components, method configurations, unpublished
checkpoints, and private implementation details are intentionally outside the
scope of the current submission-stage snapshot. The core source package will
be added after official acceptance of the accompanying article, according to
the release commitment below.

## Available baselines

| Baseline | Public configuration | Fusion point |
|---|---|---|
| Early fusion | `configs/models/baselines/dual-yolo11-early.yaml` | Input level |
| Middle fusion | `configs/models/baselines/dual-yolo11-mid.yaml` | Backbone feature level |
| Late fusion | `configs/models/baselines/dual-yolo11-late.yaml` | Detection-neck output level |

All public model configurations are executable. No placeholder model class or
non-runnable research configuration is included.

## Core-source release commitment

> [!IMPORTANT]
> The trainable ACSR core source will be released publicly after the
> accompanying article is officially accepted. The current repository marks
> the **initial manuscript submission**, not the complete method release.

The post-acceptance source package is planned to include:

| Planned public artifact | Planned location | Current status |
|---|---|---|
| DGSP trainable implementation | `ultralytics/nn/modules/fusion/dgsp.py` | Private during peer review |
| SMM-Bridge trainable implementation | `ultralytics/nn/modules/fusion/smm_bridge.py` | Private during peer review |
| ASRR and ASRRSelect trainable implementation | `ultralytics/nn/modules/fusion/asrr.py` | Private during peer review |
| Final ACSR-N, ACSR-S, and ACSR-M configurations | `configs/models/acsr-{n,s,m}.yaml` | Private during peer review |
| ACSR-specific parser and module-registration integration | Existing framework integration points | Private during peer review |
| Core-module tests and end-to-end reproduction checks | Public test and verification scripts | Private during peer review |

This commitment covers executable source code and final model configurations,
not interface-only placeholders. Checkpoint publication will be handled
separately and remains subject to third-party redistribution terms.

### Release timeline

| Time | Milestone | Public availability |
|---|---|---|
| **2026-07-17 (current)** | Initial manuscript submission | RGB-X baseline framework, dataset configurations, preparation tools, and evaluation utilities |
| During peer review | Review and revision period | Maintenance of the public baseline release; core source remains private |
| Official article acceptance (date TBD) | Core-release trigger | Acceptance status and final publication metadata will be announced |
| Within 14 calendar days after acceptance | Full core-source release | DGSP, SMM-Bridge, ASRR/ASRRSelect, final ACSR configurations, integration code, and verification tests |
| After the core release | Reproducibility follow-up | Documentation updates and eligible checkpoints or result artifacts |

The timeline will be updated with the official acceptance date and the
corresponding source-release commit when those milestones are reached.

## Installation

Create an isolated Python environment:

```bash
conda create -n rgbx-baselines python=3.10 -y
conda activate rgbx-baselines
```

Install the PyTorch build appropriate for your CUDA environment, then install
the remaining dependencies:

```bash
pip install -r requirements.txt
```

Verify the installation without downloading a dataset or checkpoint:

```bash
python smoke_test.py
```

## Dataset organization

Inputs must be genuine paired RGB and X-modality samples with matching filename
stems. Missing modalities are not synthesized by this release.

```text
dataset-root/
├── images/
│   ├── train/
│   └── val/
├── images_x/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

The exact X-modality directory is controlled by the selected dataset YAML.
Datasets are not redistributed. Download each benchmark from its original
provider and follow its license.

| Dataset | Modalities | Configuration |
|---|---|---|
| M3FD | RGB + thermal | `configs/datasets/m3fd.yaml` |
| LLVIP | RGB + thermal | `configs/datasets/llvip.yaml` |
| DroneVehicle | RGB + thermal | `configs/datasets/dronevehicle.yaml` |
| SUN RGB-D | RGB + depth | `configs/datasets/sun-rgbd.yaml` |
| NYU Depth v2 | RGB + depth | `configs/datasets/nyu-depth-v2.yaml` |
| UODAC-D | RGB + pseudo-depth | `configs/datasets/uodac.yaml` |

Sources, expected layouts, and preparation commands are documented in
[`docs/DATASETS.md`](docs/DATASETS.md).

## Usage

### Train

```bash
python train.py \
  --model configs/models/baselines/dual-yolo11-late.yaml \
  --data configs/datasets/m3fd.yaml \
  --epochs 300 \
  --batch 16
```

### Validate

```bash
python val.py \
  --weights runs/train/exp/weights/best.pt \
  --data configs/datasets/m3fd.yaml \
  --split val
```

### COCO evaluation

```bash
python val_coco.py \
  --weights runs/train/exp/weights/best.pt \
  --data configs/datasets/m3fd.yaml \
  --split val
```

The COCO evaluator reports AP, AP50, AP75, APs, APm, and APl and writes its
artifacts under `runs/cocoval/`.

### Paired inference

```bash
python predict.py \
  --weights path/to/best.pt \
  --rgb path/to/rgb.jpg \
  --x path/to/paired_x.jpg
```

## Repository layout

```text
.
├── configs/
│   ├── datasets/              # Portable RGB-X dataset definitions
│   └── models/baselines/      # Trainable public baselines
├── docs/
│   └── DATASETS.md            # Dataset sources and preparation
├── tools/                     # Dataset conversion and preparation scripts
├── ultralytics/               # Vendored paired RGB-X framework
├── train.py                   # Baseline training entry point
├── val.py                     # Validation entry point
├── val_coco.py                # COCO evaluation entry point
├── predict.py                 # Paired RGB-X inference
└── smoke_test.py              # Dataset-free baseline verification
```

## Reproducibility boundary

- Model weights, result files, datasets, private paths, and development
  artifacts are not bundled.
- Public baselines require paired inputs; single-modality synthesis and
  experimental auxiliary objectives are not part of this release.
- Dataset conversion scripts preserve no third-party data inside the
  repository.

See [`MODEL_ZOO.md`](MODEL_ZOO.md) for model availability and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream provenance.

## License

This project is distributed under the
[GNU Affero General Public License v3.0](LICENSE) and includes modified source
from [Ultralytics 8.3.163](https://github.com/ultralytics/ultralytics/tree/v8.3.163).
Dataset use remains subject to each provider's original terms.

## Citation

Software citation metadata is available in [`CITATION.cff`](CITATION.cff).

```bibtex
@software{yang2026acsr_baselines,
  author = {Yang, Changen},
  title  = {ACSR RGB-X Baseline Toolkit},
  year   = {2026},
  url    = {https://github.com/ChangenYang/ACSR}
}
```

## Contact

- Changen Yang
- Email: [24220855100020@hainanu.edu.cn](mailto:24220855100020@hainanu.edu.cn)
- GitHub: [@ChangenYang](https://github.com/ChangenYang)
