# Datasets

Download data from the original provider and follow its license. The links
below were checked on 2026-07-16.

| Dataset | Official source | Repository YAML |
|---|---|---|
| M3FD | [TarDAL authors' M3FD page](https://github.com/dlut-dimt/TarDAL#M3FD-Dataset) | `configs/datasets/m3fd.yaml` |
| LLVIP | [official LLVIP project/download page](https://bupt-ai-cz.github.io/LLVIP/) | `configs/datasets/llvip.yaml` |
| DroneVehicle | [official VisDrone repository/download page](https://github.com/VisDrone/DroneVehicle) | `configs/datasets/dronevehicle.yaml` |
| SUN RGB-D | [official benchmark](https://rgbd.cs.princeton.edu/) and [official data index](https://rgbd.cs.princeton.edu/data/) | `configs/datasets/sun-rgbd.yaml` |
| NYU Depth v2 | [official NYU page](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | `configs/datasets/nyu-depth-v2.yaml` |
| UODAC2020 | [competition site](http://www.cnurpc.org) and [public dataset mirror](https://aistudio.baidu.com/datasetdetail/25886) | `configs/datasets/uodac.yaml` |

The repository uses RGB-IR for M3FD, LLVIP, and DroneVehicle; RGB-depth for
SUN RGB-D and NYU Depth v2; and RGB plus locally generated pseudo-depth for
UODAC-D. Pseudo-depth maps are not part of the original UODAC2020 download and
are not redistributed.

## Expected layouts

```text
datasets/M3FD/{images,images_ir,labels}/{train,val}/
datasets/LLVIP/{visible,infrared}/{train,test}/
datasets/LLVIP/labels/{train,test}/
datasets/DroneVehicle/{images,infrared,labels}/{train,val,test}/
datasets/SUN_RGBD/{images,depth,labels}/{train,val}/
datasets/NYU_Depth_v2_det19/{images,depth,labels}/{train,val}/
datasets/UODAC/{images,images_depth,labels}/{train,val}/
```

Paired RGB/X images must have the same filename stem.

## Conversion commands

```bash
python tools/convert_llvip.py --root datasets/LLVIP

python tools/prepare_dronevehicle.py \
  --raw datasets/DroneVehicle_raw --out datasets/DroneVehicle --overwrite

python tools/convert_sun_rgbd.py \
  --sun-dir datasets/SUN_RGBD_raw \
  --out-root datasets/SUN_RGBD \
  --yaml datasets/SUN_RGBD.yaml --overwrite --copy-rgb

python tools/convert_nyu_det19.py \
  --pkg datasets/eccv14-data \
  --out-root datasets/NYU_Depth_v2_det19 \
  --yaml datasets/NYU_Depth_v2_det19.yaml --overwrite
```

The provided M3FD configuration uses an 8:2 split. This release does not invent
replacement split files when original or project-specific files are not
redistributable.
