# Contributing

Bug reports, documentation corrections, dataset-conversion fixes, and
reproducibility feedback for the public RGB-X baselines are welcome.

## Before opening an issue

- Search existing issues for the same problem.
- Reproduce the problem on the current `main` branch.
- Include operating-system, Python, PyTorch, CUDA, and GPU versions.
- Provide the exact command and the shortest useful traceback.
- Do not upload restricted datasets, checkpoints, credentials, private paths,
  or unpublished research material.

## Development setup

```bash
conda create -n rgbx-baselines-dev python=3.10 -y
conda activate rgbx-baselines-dev
pip install -r requirements.txt
python smoke_test.py
```

Changes should preserve portable relative paths and paired RGB/X filename
semantics. New public data tooling must link to the original provider and
document source licensing without redistributing restricted files.

## Pull requests

Keep pull requests focused, explain the motivation and validation performed,
and update the relevant documentation when behavior changes. Contributions are
distributed under the repository's AGPL-3.0 license.
