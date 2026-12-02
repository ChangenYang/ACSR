<p align="center">
  <img src="docs/assets/acsr-cover-v2.png" alt="ACSR RGB-X detection examples across six public benchmarks" width="100%">
</p>

# ACSR: Adaptive Cross-Modal State Routing

<p align="center">
  <strong>Official repository for <em>"Rethinking when, where, and how to fuse: Adaptive cross-modal state routing for condition-dependent multimodal fusion"</em> (<em>Information Fusion</em>, 2027)</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.inffus.2026.105024"><img src="https://img.shields.io/badge/Information%20Fusion-Vol.%20141%20(2027)%20105024-007398" alt="Information Fusion Vol. 141 (2027) 105024"></a>
  <a href="https://authors.elsevier.com/a/1oCaQ5a7-H2yIb"><img src="https://img.shields.io/badge/Free%20Full%20Text-50--Day%20Share%20Link%20(until%202027--01--20)-2EA44F" alt="50-Day Free Share Link"></a>
  <a href="https://doi.org/10.1016/j.inffus.2026.105024"><img src="https://img.shields.io/badge/DOI-10.1016%2Fj.inffus.2026.105024-blue" alt="DOI"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Ultralytics-8.3.163-7B68EE" alt="Ultralytics 8.3.163">
  <img src="https://img.shields.io/badge/License-AGPL--3.0-2E8B57" alt="AGPL-3.0 license">
</p>

## News & Publication

> [!NOTE]
> **Our paper has been officially accepted and published online in *Information Fusion* (Vol. 141, 2027, Article 105024)!**
>
> - **Free 50-Day Share Link (no sign-up or subscription required, valid until January 20, 2027):** https://authors.elsevier.com/a/1oCaQ5a7-H2yIb
> - **Permanent DOI:** https://doi.org/10.1016/j.inffus.2026.105024
> - **Code Release Status:** We are currently organizing, cleaning, and verifying the full ACSR core source code — **full open-source release coming soon** (targeted by **2026-12-08**, within our committed 14-day post-acceptance window).

**Title:** Rethinking when, where, and how to fuse: Adaptive cross-modal state routing for condition-dependent multimodal fusion

**Authors:** Changen Yang, Wei Zhang, Zhuhua Hu, Xi Liang, Jian Luo, Wenhao Jiang, Gaosheng Liu, Ahmed Elazab\*, Zhi Zhou\*

## Scope

This repository hosts the official codebase for **ACSR** alongside a public
baseline toolkit for paired visible and complementary-modality (RGB-X) object
detection. The current public snapshot provides:

- trainable early-, middle-, and late-fusion YOLO11 baselines;
- paired RGB-X training, validation, prediction, and COCO evaluation;
- dataset configurations for six public benchmarks;
- dataset conversion and preparation utilities.

Following official acceptance and online publication of the article, we are
actively organizing and verifying the full ACSR core source package (DGSP,
SMM-Bridge, ASRR/ASRRSelect, final model configurations, and verification
scripts) for imminent open-source release according to the schedule below.

## Available baselines

| Baseline | Public configuration | Fusion point |
|---|---|---|
| Early fusion | `configs/models/baselines/dual-yolo11-early.yaml` | Input level |
| Middle fusion | `configs/models/baselines/dual-yolo11-mid.yaml` | Backbone feature level |
| Late fusion | `configs/models/baselines/dual-yolo11-late.yaml` | Detection-neck output level |

All public model configurations are executable. No placeholder model class or
non-runnable research configuration is included.

## Core-source release status

> [!IMPORTANT]
> **Full source code coming soon!** The accompanying article was officially
> accepted on **2026-11-24** and published online on **2026-11-26**. We are
> currently organizing the codebase, polishing documentation, and running
> end-to-end verification tests for public release (targeted by **2026-12-08**,
> within the committed 14 calendar days after acceptance).

The upcoming core source package will include:

| Planned public artifact | Planned location | Current status |
|---|---|---|
| DGSP trainable implementation | `ultralytics/nn/modules/fusion/dgsp.py` | Organizing & verifying (coming soon, target: by 2026-12-08) |
| SMM-Bridge trainable implementation | `ultralytics/nn/modules/fusion/smm_bridge.py` | Organizing & verifying (coming soon, target: by 2026-12-08) |
| ASRR and ASRRSelect trainable implementation | `ultralytics/nn/modules/fusion/asrr.py` | Organizing & verifying (coming soon, target: by 2026-12-08) |
| Final ACSR-N, ACSR-S, and ACSR-M configurations | `configs/models/acsr-{n,s,m}.yaml` | Organizing & verifying (coming soon, target: by 2026-12-08) |
| ACSR-specific parser and module-registration integration | Existing framework integration points | Organizing & verifying (coming soon, target: by 2026-12-08) |
| Core-module tests and end-to-end reproduction checks | Public test and verification scripts | Organizing & verifying (coming soon, target: by 2026-12-08) |

This release covers executable source code and final model configurations,
not interface-only placeholders. Checkpoint publication will be handled
separately and remains subject to third-party redistribution terms.

### Publication & release timeline

| Date | Milestone | Status / Public availability |
|---|---|---|
| **2026-07-17** | Initial manuscript submission (`Received`) | Done — released public RGB-X baseline toolkit, dataset configs, preparation tools, and COCO evaluation utilities |
| **2026-11-23** | Revised manuscript submission (`Received in revised form`) | Done — completed peer-review revisions |
| **2026-11-24** | Official article acceptance (`Accepted`) | Done — accepted by *Information Fusion*; triggered post-acceptance core-source release |
| **2026-11-26** | Online publication (`Available online`) | Done — published in *Information Fusion*, Vol. 141 (2027), Article 105024 ([DOI](https://doi.org/10.1016/j.inffus.2026.105024)) |
| **2026-12-01 (current)** | Publication announcement & Share Link | Done — [50-day free Share Link](https://authors.elsevier.com/a/1oCaQ5a7-H2yIb) active through **2027-01-20** |
| **By 2026-12-08 (in progress)** | Full core-source release (within 14 days of acceptance) | Organizing & verifying DGSP, SMM-Bridge, ASRR/ASRRSelect, final ACSR configs, integration code, and tests |
| After core release | Reproducibility follow-up | Documentation updates and eligible checkpoints or result artifacts |

This timeline will be updated with the source-release commit once the core
code package is published.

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

If you find this work or toolkit useful in your research, please cite our
*Information Fusion* article (also configured in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{yang2027acsr,
  author  = {Yang, Changen and Zhang, Wei and Hu, Zhuhua and Liang, Xi and Luo, Jian and Jiang, Wenhao and Liu, Gaosheng and Elazab, Ahmed and Zhou, Zhi},
  title   = {Rethinking when, where, and how to fuse: Adaptive cross-modal state routing for condition-dependent multimodal fusion},
  journal = {Information Fusion},
  volume  = {141},
  pages   = {105024},
  year    = {2027},
  issn    = {1566-2535},
  doi     = {10.1016/j.inffus.2026.105024},
  url     = {https://doi.org/10.1016/j.inffus.2026.105024}
}
```

For citing the public software repository directly:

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
- Email: [ChangenYang@hainanu.edu.cn](mailto:ChangenYang@hainanu.edu.cn) / [24220855100020@hainanu.edu.cn](mailto:24220855100020@hainanu.edu.cn)
- GitHub: [@ChangenYang](https://github.com/ChangenYang)
