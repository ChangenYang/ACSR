# Ultralytics YOLO 🚀, AGPL-3.0 license

"""Multimodal augment utilities."""

import numpy as np
import cv2
from ultralytics.utils import LOGGER
from ultralytics.data.augment import (
    Mosaic,
    MixUp,
    Compose,
    RandomPerspective,
    LetterBox,
    BaseMixTransform,
)
from ultralytics.data.augment import RandomFlip as V8RandomFlip
import random
try:
    import albumentations as A
    _ALBU_OK = True
except Exception:
    _ALBU_OK = False


class MultiModalRandomHSV:
    """Multi modal random hsv."""
    
    def __init__(self, hgain=0.5, sgain=0.5, vgain=0.5) -> None:
        """Init."""
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain
        
    def __call__(self, labels):
        """Call."""
        img = labels["img"]
        
        if len(img.shape) != 3 or img.shape[2] < 4:
            LOGGER.warning(f"MultiModalRandomHSV expects 3+Xch image, got shape {img.shape}")
            return labels
            
        if not (self.hgain or self.sgain or self.vgain):
            return labels
            
        rgb_img = img[:, :, :3].copy()
        x_img = img[:, :, 3:].copy()
        
        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
        
        hue, sat, val = cv2.split(cv2.cvtColor(rgb_img, cv2.COLOR_BGR2HSV))
        dtype = rgb_img.dtype
        
        x = np.arange(0, 256, dtype=r.dtype)
        lut_hue = ((x * r[0]) % 180).astype(dtype)
        lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
        
        im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        
        cv2.cvtColor(im_hsv, cv2.COLOR_HSV2BGR, dst=rgb_img)
        
        enhanced_img = np.concatenate([rgb_img, x_img], axis=2)
        
        labels["img"] = enhanced_img
        
        return labels


class BaseMultiModalTransform:
    """Base multi modal transform."""
    
    @staticmethod
    def split_modalities(img):
        """Split modalities."""
        if len(img.shape) != 3 or img.shape[2] < 4:
            raise ValueError(f"Expected 3+Xch image, got shape {img.shape}")
        
        rgb_img = img[:, :, :3]
        x_img = img[:, :, 3:]
        return rgb_img, x_img
    
    @staticmethod  
    def merge_modalities(rgb_img, x_img):
        """Merge modalities."""
        return np.concatenate([rgb_img, x_img], axis=2)
    
    @staticmethod
    def validate_input(img):
        """Validate input."""
        return len(img.shape) == 3 and img.shape[2] >= 4


class MultiModalRandomFlip(BaseMultiModalTransform):
    """Multi modal random flip."""
    
    def __init__(self, p=0.5, direction="horizontal"):
        """Init."""
        assert direction in {"horizontal", "vertical"}, f"direction must be 'horizontal' or 'vertical', got {direction}"
        assert 0 <= p <= 1.0, f"probability must be in [0, 1], got {p}"
        
        self.p = p
        self.direction = direction
        
    def __call__(self, labels):
        """Call."""
        img = labels["img"]
        
        if not self.validate_input(img):
            LOGGER.warning(f"MultiModalRandomFlip expects 3+Xch image, got shape {img.shape}")
            return labels
            
        if np.random.random() > self.p:
            return labels
            
        if self.direction == "horizontal":
            img = np.fliplr(img)
        else:  # vertical
            img = np.flipud(img)
            
        labels["img"] = np.ascontiguousarray(img)
        return labels


def create_multimodal_transforms(rgb_transforms, preserve_x_modality=True):
    """Create multimodal transforms."""
    LOGGER.info("create_multimodal_transforms is under development")
    return []


class MultiModalMosaic(Mosaic):
    """Multi modal mosaic."""

    def get_indexes(self, buffer=True):
        """Get indexes."""
        if hasattr(self.dataset, 'get_valid_indices'):
            valid_indices = self.dataset.get_valid_indices()
        else:
            valid_indices = list(range(len(self.dataset)))
            LOGGER.warning("Dataset does not have get_valid_indices method, using all indices for Mosaic")

        num_needed = self.n - 1

        if len(valid_indices) < num_needed:
            LOGGER.warning(f"Not enough valid multimodal images ({len(valid_indices)}) for Mosaic augmentation")
            if len(valid_indices) == 0:
                return [0] * num_needed
            return [valid_indices[np.random.randint(0, len(valid_indices))] for _ in range(num_needed)]

        selected_indices = np.random.choice(len(valid_indices), num_needed, replace=False)
        return [valid_indices[i] for i in selected_indices]


class MultiModalMixUp(MixUp):
    """Multi modal mix up."""

    def get_indexes(self):
        """Get indexes."""
        if hasattr(self.dataset, 'get_valid_indices'):
            valid_indices = self.dataset.get_valid_indices()
        else:
            valid_indices = list(range(len(self.dataset)))
            LOGGER.warning("Dataset does not have get_valid_indices method, using all indices for MixUp")

        if len(valid_indices) < 2:
            LOGGER.warning(f"Not enough valid multimodal images ({len(valid_indices)}) for MixUp augmentation")
            return [valid_indices[0] if valid_indices else 0]

        return [valid_indices[np.random.choice(len(valid_indices))]]


__all__ = [
    "MultiModalRandomHSV",
    "BaseMultiModalTransform",
    "MultiModalRandomFlip",
    "create_multimodal_transforms",
    "MultiModalMosaic",
    "MultiModalMixUp",
]


class MultiModalAlbumentations(BaseMultiModalTransform):
    """Multi modal albumentations."""

    def __init__(self, p: float = 1.0, cfg=None, target: str = "rgb"):
        """Init."""
        assert target in {"rgb", "x"}
        self.p = p
        self.cfg = cfg or []
        self.target = target
        self._transform_cache = {}
        if not _ALBU_OK:
            raise ImportError(
                "MultiModalAlbumentations requires 'albumentations>=1.0.3'. "
                "Install via: pip install -U albumentations, or disable by setting mm_rgb_albu_enable=false/mm_x_non_geo_enable=false."
            )

    def _build_transform(self, channels: int):
        if not _ALBU_OK:
            return None
        allowed_3 = {"RandomBrightnessContrast", "CLAHE", "RandomGamma", "ToGray", "ImageCompression", "GaussianNoise"}
        allowed_1 = {"CLAHE", "RandomGamma", "GaussianNoise"}
        allowed = allowed_3 if channels == 3 else allowed_1
        T = []
        if self.cfg:
            for item in self.cfg:
                tname = item.get("type")
                if tname not in allowed:
                    raise ValueError(
                        f"MultiModalAlbumentations[{self.target} ch={channels}]: transform '{tname}' not allowed (spatial or incompatible)."
                    )
                params = {k: v for k, v in item.items() if k != "type"}
                try:
                    T.append(getattr(A, tname)(**params))
                except Exception as e:
                    raise ValueError(f"Invalid params for {tname}: {e}")
        else:
            if channels == 3:
                T = [
                    A.RandomBrightnessContrast(p=0.2),
                    A.CLAHE(p=0.1),
                    A.RandomGamma(p=0.1),
                    A.ImageCompression(quality_range=(80, 100), p=0.05),
                ]
            else:
                T = [
                    A.RandomGamma(p=0.1),
                    A.CLAHE(p=0.1),
                    A.GaussianNoise(p=0.1),
                ]
        return A.Compose(T)

    def __call__(self, labels):
        if random.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None or not self.validate_input(img):
            return labels
        rgb = img[:, :, :3]
        x = img[:, :, 3:]

        if self.target == "rgb":
            ch = rgb.shape[2]
            key = (self.target, ch)
            if key not in self._transform_cache:
                self._transform_cache[key] = self._build_transform(ch)
            t = self._transform_cache[key]
            if t is not None:
                rgb = t(image=rgb)["image"]
        else:  # target == 'x'
            ch = x.shape[2] if x.ndim == 3 else 1
            if x.ndim == 2:
                x = x[:, :, np.newaxis]
                ch = 1
            key = (self.target, ch)
            if key not in self._transform_cache:
                self._transform_cache[key] = self._build_transform(ch)
            t = self._transform_cache[key]
            if t is not None:
                x = t(image=x)["image"]

        labels["img"] = np.concatenate([rgb, x], axis=2)
        return labels


class MultiModalAsyncPerturb(BaseMultiModalTransform):
    """Multi modal async perturb."""

    def __init__(self, p: float = 0.0, translate_px=(1, 2), rotate_deg=(-0.5, 0.5), target: str = "x", border: int = 114):
        assert 0.0 <= p <= 1.0
        assert target in {"x", "rgb", "random"}
        self.p = p
        self.translate_px = translate_px
        self.rotate_deg = rotate_deg
        self.target = target
        self.border = border

    def __call__(self, labels):
        if random.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None or not self.validate_input(img):
            return labels
        H, W, C = img.shape
        rgb = img[:, :, :3].copy()
        x = img[:, :, 3:].copy()
        target = self.target
        if target == "random":
            target = random.choice(["rgb", "x"]) if C >= 4 else "rgb"

        tx = random.randint(self.translate_px[0], self.translate_px[1]) * random.choice([-1, 1])
        ty = random.randint(self.translate_px[0], self.translate_px[1]) * random.choice([-1, 1])
        angle = random.uniform(self.rotate_deg[0], self.rotate_deg[1])
        M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
        M[:, 2] += (tx, ty)

        if target == "rgb":
            rgb = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(self.border, self.border, self.border))
        else:
            if x.ndim == 3 and x.shape[2] > 0:
                x = cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(self.border, self.border, self.border))

        labels["img"] = np.concatenate([rgb, x], axis=2)
        return labels


class MultiModalModalDropout(BaseMultiModalTransform):
    """Multi modal modal dropout."""

    def __init__(self, p: float = 0.0, area: tuple = (0.02, 0.15), ratio: tuple = (0.5, 2.0),
                 target: str = "x", fill: str = "zero", fill_const: int = 114):
        assert 0.0 <= p <= 1.0
        assert target in {"x", "rgb", "random"}
        assert fill in {"zero", "one", "const", "noise"}
        self.p = p
        self.area = area
        self.ratio = ratio
        self.target = target
        self.fill = fill
        self.fill_const = fill_const

    def __call__(self, labels):
        if random.random() > self.p:
            return labels
        img = labels.get("img")
        if img is None or not self.validate_input(img):
            return labels
        H, W, C = img.shape
        rgb = img[:, :, :3].copy()
        x = img[:, :, 3:].copy()

        area = random.uniform(*self.area) * H * W
        aspect = random.uniform(*self.ratio)
        h = int(max(1, round(np.sqrt(area / aspect))))
        w = int(max(1, round(np.sqrt(area * aspect))))
        if h > H: h = H
        if w > W: w = W
        y1 = random.randint(0, H - h)
        x1 = random.randint(0, W - w)

        def _fill_patch(tensor):
            if self.fill == "zero":
                tensor[y1:y1 + h, x1:x1 + w, ...] = 0
            elif self.fill == "one":
                tensor[y1:y1 + h, x1:x1 + w, ...] = 255
            elif self.fill == "const":
                tensor[y1:y1 + h, x1:x1 + w, ...] = self.fill_const
            else:  # noise
                patch_shape = tensor[y1:y1 + h, x1:x1 + w, ...].shape
                tensor[y1:y1 + h, x1:x1 + w, ...] = np.random.randint(0, 256, size=patch_shape, dtype=tensor.dtype)

        target = self.target
        if target == "random":
            target = random.choice(["rgb", "x"]) if C >= 4 else "rgb"
        if target == "rgb":
            _fill_patch(rgb)
        else:
            _fill_patch(x)

        labels["img"] = np.concatenate([rgb, x], axis=2)
        return labels


class MultiModalIRNonGeoAug(BaseMultiModalTransform):
    """Multi modal irnon geo aug."""

    _IR_SYNONYMS = {"ir", "infrared", "thermal", "the"}

    def __init__(self, ops_cfg=None):
        self.ops = self._normalize_ops_cfg(ops_cfg)

    @staticmethod
    def _normalize_ops_cfg(ops_cfg):
        if ops_cfg is None:
            return {
                "windowing": {"p": 0.5, "lo_hi_percentile": [[3, 97], [5, 95]]},
                "clahe": {"p": 0.3, "clip_limit": [1.5, 3.0], "tile_grid": [8, 8]},
                "gamma": {"p": 0.3, "range": [0.7, 1.4]},
                "invert_hot": {"p": 0.1},
                "noise": {"p": 0.2, "sigma": [1, 3]},
                "drift": {"p": 0.2, "offset": [-5, 5], "scale": [0.95, 1.05]},
            }
        if isinstance(ops_cfg, list):
            norm = {}
            for item in ops_cfg:
                if not isinstance(item, dict) or len(item) != 1:
                    raise ValueError("mm_ir_ops_cfg list items must be single-key dicts like [{'gamma': {...}}]")
                k = list(item.keys())[0]
                norm[k] = item[k]
            return norm
        if not isinstance(ops_cfg, dict):
            raise ValueError("mm_ir_ops_cfg must be dict or list of dicts")
        return ops_cfg

    @staticmethod
    def _ensure_3d(x):
        if x.ndim == 2:
            x = x[:, :, np.newaxis]
        return x

    @staticmethod
    def _maxv_from_dtype(dtype):
        if dtype == np.uint8:
            return 255
        if dtype == np.uint16:
            return 65535
        return 1.0

    @staticmethod
    def _rand_from_range(r):
        if isinstance(r, (list, tuple)) and len(r) == 2:
            return random.uniform(r[0], r[1])
        return float(r)

    @staticmethod
    def _choice_from_list(L):
        if isinstance(L, (list, tuple)) and len(L) > 0:
            return random.choice(L)
        return L

    @staticmethod
    def _clip_cast(x, maxv, dtype):
        x = np.clip(x, 0, maxv)
        if dtype == np.uint8:
            return x.astype(np.uint8)
        if dtype == np.uint16:
            return x.astype(np.uint16)
        return x.astype(np.float32)

    def _op_windowing(self, x, cfg, maxv, dtype):
        percs = cfg.get("lo_hi_percentile", [[5, 95]])
        lohi = self._choice_from_list(percs)
        lo_p, hi_p = float(lohi[0]), float(lohi[1])
        x_f = x.astype(np.float32)
        H, W, C = x.shape
        for c in range(C):
            ch = x_f[:, :, c]
            lo = np.percentile(ch, lo_p)
            hi = np.percentile(ch, hi_p)
            if hi <= lo:
                continue
            ch = (ch - lo) / (hi - lo) * maxv
            x_f[:, :, c] = ch
        return self._clip_cast(x_f, maxv, dtype)

    def _op_clahe(self, x, cfg, maxv, dtype):
        clip_limit = self._rand_from_range(cfg.get("clip_limit", [1.5, 3.0]))
        tile_grid = cfg.get("tile_grid", [8, 8])
        H, W, C = x.shape
        out = np.empty_like(x)
        for c in range(C):
            ch = x[:, :, c]
            if dtype == np.uint8:
                src = ch
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                out[:, :, c] = clahe.apply(src)
            elif dtype == np.uint16:
                scale = 255.0 / maxv
                ch8 = (ch.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                y8 = clahe.apply(ch8).astype(np.float32)
                out[:, :, c] = self._clip_cast(y8 / 255.0 * maxv, maxv, dtype)
            else:
                ch8 = (ch * 255.0).clip(0, 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                y8 = clahe.apply(ch8).astype(np.float32)
                out[:, :, c] = np.clip(y8 / 255.0, 0, 1.0)
        return out

    def _op_gamma(self, x, cfg, maxv, dtype):
        g = self._rand_from_range(cfg.get("range", [0.7, 1.4]))
        if dtype in (np.uint8, np.uint16):
            L = int(maxv) + 1
            idx = np.arange(L, dtype=np.float32) / maxv
            lut = (np.power(idx, g) * maxv).round().clip(0, maxv).astype(dtype)
            if x.ndim == 3 and x.shape[2] > 1:
                return cv2.LUT(x, lut)
            else:
                return self._clip_cast(lut[x], maxv, dtype)
        else:
            x_f = np.power(x.astype(np.float32) / maxv, g) * maxv
            return self._clip_cast(x_f, maxv, dtype)

    def _op_invert(self, x, maxv, dtype):
        return self._clip_cast(maxv - x, maxv, dtype)

    def _op_noise(self, x, cfg, maxv, dtype):
        sigma = self._rand_from_range(cfg.get("sigma", [1, 3]))
        scale = (maxv / 255.0) if dtype in (np.uint16,) else 1.0
        noise = np.random.normal(0.0, sigma * scale, size=x.shape).astype(np.float32)
        x_f = x.astype(np.float32) + noise
        return self._clip_cast(x_f, maxv, dtype)

    def _op_drift(self, x, cfg, maxv, dtype):
        offset = self._rand_from_range(cfg.get("offset", [-5, 5]))
        scale = self._rand_from_range(cfg.get("scale", [0.95, 1.05]))
        off_scale = (maxv / 255.0) if dtype in (np.uint16,) else 1.0
        x_f = x.astype(np.float32) * float(scale) + float(offset) * off_scale
        return self._clip_cast(x_f, maxv, dtype)


    def _apply_ir_op(self, op_name, x, cfg, maxv, dtype):
        if op_name == "windowing":
            return self._op_windowing(x, cfg, maxv, dtype)
        if op_name == "clahe":
            return self._op_clahe(x, cfg, maxv, dtype)
        if op_name == "gamma":
            return self._op_gamma(x, cfg, maxv, dtype)
        if op_name == "invert_hot":
            return self._op_invert(x, maxv, dtype)
        if op_name == "noise":
            return self._op_noise(x, cfg, maxv, dtype)
        if op_name == "drift":
            return self._op_drift(x, cfg, maxv, dtype)
        raise ValueError(f"Unsupported IR op '{op_name}'")

    def __call__(self, labels):
        img = labels.get("img")
        if img is None or not self.validate_input(img):
            return labels
        rgb = img[:, :, :3]
        x = img[:, :, 3:]
        x = self._ensure_3d(x)
        dtype = x.dtype
        maxv = self._maxv_from_dtype(dtype)

        for name, cfg in self.ops.items():
            p = float(cfg.get("p", 1.0))
            if random.random() > p:
                continue
            x = self._apply_ir_op(name, x, cfg, maxv, dtype)

        labels["img"] = np.concatenate([rgb, x], axis=2)
        return labels


class MultiModalDepthNonGeoAug(BaseMultiModalTransform):
    """Multi modal depth non geo aug."""

    _DEPTH_SYNONYMS = {"depth", "dep", "disparity", "tof", "lidar", "z", "dmap"}

    def __init__(self, ops_cfg=None):
        self.ops = self._normalize_ops_cfg(ops_cfg)

    @staticmethod
    def _normalize_ops_cfg(ops_cfg):
        if ops_cfg is None:
            return {
                "windowing": {"p": 0.5, "lo_hi_percentile": [[2, 98], [5, 95]]},
                "calib_drift": {"p": 0.3, "scale": [0.98, 1.02], "offset": [-5, 5]},
                "quantize": {"p": 0.2, "bits": [10, 12, 16]},
                "noise": {"p": 0.3, "type": "gauss", "k0": [0, 2], "k1": [0.0, 0.01]},
                "gamma": {"p": 0.2, "range": [0.9, 1.1]},
                "clahe": {"p": 0.2, "clip_limit": [1.5, 3.0], "tile_grid": [8, 8]},
                "holes": {"p": 0.2, "mode": "sparse", "density": [0.005, 0.02], "preserve_invalid": True},
            }
        if isinstance(ops_cfg, list):
            norm = {}
            for item in ops_cfg:
                if not isinstance(item, dict) or len(item) != 1:
                    raise ValueError("mm_depth_ops_cfg list items must be single-key dicts like [{'gamma': {...}}]")
                k = list(item.keys())[0]
                norm[k] = item[k]
            return norm
        if not isinstance(ops_cfg, dict):
            raise ValueError("mm_depth_ops_cfg must be dict or list of dicts")
        return ops_cfg

    @staticmethod
    def _ensure_3d(x):
        if x.ndim == 2:
            x = x[:, :, np.newaxis]
        return x

    @staticmethod
    def _maxv_from_dtype(dtype):
        if dtype == np.uint8:
            return 255
        if dtype == np.uint16:
            return 65535
        return 1.0

    @staticmethod
    def _clip_cast(x, maxv, dtype):
        x = np.clip(x, 0, maxv)
        if dtype == np.uint8:
            return x.astype(np.uint8)
        if dtype == np.uint16:
            return x.astype(np.uint16)
        return x.astype(np.float32)

    @staticmethod
    def _rand_from_range(r):
        if isinstance(r, (list, tuple)) and len(r) == 2:
            return random.uniform(r[0], r[1])
        return float(r)

    @staticmethod
    def _choice_from_list(L):
        if isinstance(L, (list, tuple)) and len(L) > 0:
            return random.choice(L)
        return L

    @staticmethod
    def _make_invalid_mask(x, dtype, invalid_code=None):
        H, W, C = x.shape
        mask = np.zeros((H, W, 1), dtype=bool)
        if invalid_code is None:
            if dtype in (np.uint8, np.uint16):
                invalid_candidates = [0]
            else:
                invalid_candidates = [np.nan]
        else:
            invalid_candidates = invalid_code if isinstance(invalid_code, (list, tuple)) else [invalid_code]
        for code in invalid_candidates:
            if isinstance(code, float) and np.isnan(code):
                mask |= np.any(np.isnan(x), axis=2, keepdims=True)
            else:
                mask |= np.any(x == code, axis=2, keepdims=True)
        return mask

    def _apply_windowing(self, x, cfg, maxv, dtype, invalid_mask):
        percs = cfg.get("lo_hi_percentile", [[5, 95]])
        lohi = self._choice_from_list(percs)
        lo_p, hi_p = float(lohi[0]), float(lohi[1])
        out = x.astype(np.float32).copy()
        H, W, C = x.shape
        for c in range(C):
            ch = x[:, :, c].astype(np.float32)
            valid = ~invalid_mask[:, :, 0]
            if np.count_nonzero(valid) < 10:
                continue
            vals = ch[valid]
            lo = np.percentile(vals, lo_p)
            hi = np.percentile(vals, hi_p)
            if hi <= lo:
                continue
            ch2 = (ch - lo) / (hi - lo) * maxv
            out[:, :, c] = ch2
        out = self._clip_cast(out, maxv, dtype)
        out[invalid_mask.repeat(out.shape[2], axis=2)] = x[invalid_mask.repeat(out.shape[2], axis=2)]
        return out

    def _apply_calib_drift(self, x, cfg, maxv, dtype, invalid_mask):
        a = self._rand_from_range(cfg.get("scale", [0.98, 1.02]))
        b = self._rand_from_range(cfg.get("offset", [-5, 5]))
        out = x.astype(np.float32)
        out = out * float(a) + float(b) * (maxv / 255.0 if dtype == np.uint16 else 1.0)
        out = self._clip_cast(out, maxv, dtype)
        out[invalid_mask.repeat(out.shape[2], axis=2)] = x[invalid_mask.repeat(out.shape[2], axis=2)]
        return out

    def _apply_quantize(self, x, cfg, maxv, dtype, invalid_mask):
        bits = int(round(self._choice_from_list(cfg.get("bits", [12]))))
        levels = max(2, 1 << bits)
        step = maxv / (levels - 1)
        out = x.astype(np.float32)
        out = np.round(out / step) * step
        out = self._clip_cast(out, maxv, dtype)
        out[invalid_mask.repeat(out.shape[2], axis=2)] = x[invalid_mask.repeat(out.shape[2], axis=2)]
        return out

    def _apply_noise(self, x, cfg, maxv, dtype, invalid_mask):
        t = str(cfg.get("type", "gauss")).lower()
        k0 = self._rand_from_range(cfg.get("k0", [0, 2]))
        k1 = self._rand_from_range(cfg.get("k1", [0.0, 0.01]))
        x_f = x.astype(np.float32)
        z_norm = x_f / float(maxv)
        sigma = k0 + k1 * z_norm  # H,W,C
        if dtype == np.uint16:
            scale = maxv / 255.0
        else:
            scale = 1.0
        if t == "speckle":
            n = np.random.normal(0.0, sigma, size=x.shape).astype(np.float32)
            y = x_f + x_f * n * scale
        else:
            n = np.random.normal(0.0, sigma * scale, size=x.shape).astype(np.float32)
            y = x_f + n
        y = self._clip_cast(y, maxv, dtype)
        y[invalid_mask.repeat(y.shape[2], axis=2)] = x[invalid_mask.repeat(y.shape[2], axis=2)]
        return y

    def _apply_gamma(self, x, cfg, maxv, dtype, invalid_mask):
        g = self._rand_from_range(cfg.get("range", [0.95, 1.05]))
        if dtype in (np.uint8, np.uint16):
            L = int(maxv) + 1
            idx = np.arange(L, dtype=np.float32) / maxv
            lut = (np.power(idx, g) * maxv).round().clip(0, maxv).astype(dtype)
            if x.ndim == 3 and x.shape[2] > 1:
                y = cv2.LUT(x, lut)
            else:
                y = self._clip_cast(lut[x], maxv, dtype)
        else:
            y = np.power(x.astype(np.float32) / maxv, g) * maxv
            y = self._clip_cast(y, maxv, dtype)
        y[invalid_mask.repeat(y.shape[2], axis=2)] = x[invalid_mask.repeat(y.shape[2], axis=2)]
        return y

    def _apply_clahe(self, x, cfg, maxv, dtype, invalid_mask):
        clip_limit = self._rand_from_range(cfg.get("clip_limit", [1.5, 3.0]))
        tile_grid = cfg.get("tile_grid", [8, 8])
        H, W, C = x.shape
        out = np.empty_like(x)
        for c in range(C):
            ch = x[:, :, c]
            if dtype == np.uint8:
                src = ch
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                out[:, :, c] = clahe.apply(src)
            elif dtype == np.uint16:
                scale = 255.0 / maxv
                ch8 = (ch.astype(np.float32) * scale).clip(0, 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                y8 = clahe.apply(ch8).astype(np.float32)
                out[:, :, c] = self._clip_cast(y8 / 255.0 * maxv, maxv, dtype)
            else:
                ch8 = (ch * 255.0).clip(0, 255).astype(np.uint8)
                clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid[0]), int(tile_grid[1])))
                y8 = clahe.apply(ch8).astype(np.float32)
                out[:, :, c] = np.clip(y8 / 255.0, 0, 1.0)
        out[invalid_mask.repeat(out.shape[2], axis=2)] = x[invalid_mask.repeat(out.shape[2], axis=2)]
        return out

    def _apply_holes(self, x, cfg, maxv, dtype, invalid_mask):
        mode = str(cfg.get("mode", "sparse")).lower()
        dens = self._rand_from_range(cfg.get("density", [0.005, 0.02]))
        preserve_invalid = bool(cfg.get("preserve_invalid", True))
        H, W, C = x.shape
        num = int(round(H * W * dens))
        if num <= 0:
            return x
        ys = np.random.randint(0, H, size=num)
        xs = np.random.randint(0, W, size=num)
        out = x.copy()
        if dtype in (np.uint8, np.uint16):
            fill = 0
        else:
            fill = np.nan
        out[ys, xs, :] = fill
        if preserve_invalid:
            out[invalid_mask.repeat(out.shape[2], axis=2)] = x[invalid_mask.repeat(out.shape[2], axis=2)]
        return out

    def _apply_op(self, name, x, cfg, maxv, dtype, invalid_mask):
        if name == "windowing":
            return self._apply_windowing(x, cfg, maxv, dtype, invalid_mask)
        if name == "calib_drift":
            return self._apply_calib_drift(x, cfg, maxv, dtype, invalid_mask)
        if name == "quantize":
            return self._apply_quantize(x, cfg, maxv, dtype, invalid_mask)
        if name == "noise":
            return self._apply_noise(x, cfg, maxv, dtype, invalid_mask)
        if name == "gamma":
            return self._apply_gamma(x, cfg, maxv, dtype, invalid_mask)
        if name == "clahe":
            return self._apply_clahe(x, cfg, maxv, dtype, invalid_mask)
        if name == "holes":
            return self._apply_holes(x, cfg, maxv, dtype, invalid_mask)
        raise ValueError(f"Unsupported depth op '{name}'")

    def __call__(self, labels):
        img = labels.get("img")
        if img is None or not self.validate_input(img):
            return labels
        rgb = img[:, :, :3]
        x = img[:, :, 3:]
        x = self._ensure_3d(x)
        dtype = x.dtype
        maxv = self._maxv_from_dtype(dtype)
        invalid_mask = self._make_invalid_mask(x, dtype)

        for name, cfg in self.ops.items():
            p = float(cfg.get("p", 1.0))
            if random.random() > p:
                continue
            x = self._apply_op(name, x, cfg, maxv, dtype, invalid_mask)

        labels["img"] = np.concatenate([rgb, x], axis=2)
        return labels


def mm_transforms(dataset, imgsz: int, hyp) -> Compose:
    """Mm transforms."""
    mm_mosaic = MultiModalMosaic(dataset, imgsz=imgsz, p=getattr(hyp, 'mosaic', 0.0))
    affine = RandomPerspective(
        degrees=hyp.degrees,
        translate=hyp.translate,
        scale=hyp.scale,
        shear=hyp.shear,
        perspective=hyp.perspective,
        pre_transform=LetterBox(new_shape=(imgsz, imgsz)),
    )
    pre_transform = Compose([mm_mosaic, affine])

    tfl = [pre_transform]

    if getattr(hyp, 'mm_async_geo_p', 0.0) > 0.0:
        tfl.append(
            MultiModalAsyncPerturb(
                p=getattr(hyp, 'mm_async_geo_p', 0.0),
                translate_px=tuple(getattr(hyp, 'mm_async_geo_translate_px', [1, 2])),
                rotate_deg=tuple(getattr(hyp, 'mm_async_geo_rotate_deg', [-0.5, 0.5])),
                target=getattr(hyp, 'mm_async_geo_target', 'x'),
                border=getattr(hyp, 'mm_async_geo_border', 114),
            )
        )

    tfl.append(MultiModalMixUp(dataset, pre_transform=pre_transform, p=getattr(hyp, 'mixup', 0.0)))

    if getattr(hyp, 'mm_modal_dropout_p', 0.0) > 0.0:
        tfl.append(
            MultiModalModalDropout(
                p=getattr(hyp, 'mm_modal_dropout_p', 0.0),
                area=tuple(getattr(hyp, 'mm_modal_dropout_area', [0.02, 0.15])),
                ratio=tuple(getattr(hyp, 'mm_modal_dropout_ratio', [0.5, 2.0])),
                target=getattr(hyp, 'mm_modal_dropout_target', 'x'),
                fill=getattr(hyp, 'mm_modal_dropout_fill', 'zero'),
                fill_const=getattr(hyp, 'mm_modal_dropout_fill_const', 114),
            )
        )

    # if getattr(hyp, 'mm_ir_aug_enable', False):
    #     x_mod = None
    #     try:
    #         x_mod = getattr(dataset, 'x_modality', None)
    #     except Exception:
    #         x_mod = None
    #     if not x_mod and isinstance(getattr(dataset, 'data', None), dict):
    #         x_mod = dataset.data.get('x_modality')
    #     if x_mod is None:
    #     else:
    #         if str(x_mod).lower() in MultiModalIRNonGeoAug._IR_SYNONYMS:
    #             tfl.append(MultiModalIRNonGeoAug(ops_cfg=getattr(hyp, 'mm_ir_ops_cfg', None)))

    # if getattr(hyp, 'mm_depth_aug_enable', False):
    #     x_mod = None
    #     try:
    #         x_mod = getattr(dataset, 'x_modality', None)
    #     except Exception:
    #         x_mod = None
    #     if not x_mod and isinstance(getattr(dataset, 'data', None), dict):
    #         x_mod = dataset.data.get('x_modality')
    #     if x_mod is None:
    #     else:
    #         if str(x_mod).lower() in MultiModalDepthNonGeoAug._DEPTH_SYNONYMS:
    #             tfl.append(MultiModalDepthNonGeoAug(ops_cfg=getattr(hyp, 'mm_depth_ops_cfg', None)))

    if getattr(hyp, 'mm_rgb_albu_enable', False):
        tfl.append(MultiModalAlbumentations(p=1.0, cfg=getattr(hyp, 'mm_rgb_albu_cfg', []), target='rgb'))

    if getattr(hyp, 'mm_x_non_geo_enable', False):
        tfl.append(MultiModalAlbumentations(p=1.0, cfg=getattr(hyp, 'mm_x_non_geo_cfg', []), target='x'))

    # RGB HSV
    tfl.append(MultiModalRandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v))

    tfl.append(V8RandomFlip(direction="vertical", p=hyp.flipud))
    tfl.append(V8RandomFlip(direction="horizontal", p=hyp.fliplr))

    return Compose(tfl)


__all__ += [
    "MultiModalAlbumentations",
    "MultiModalAsyncPerturb",
    "MultiModalModalDropout",
    "MultiModalIRNonGeoAug",
    "MultiModalDepthNonGeoAug",
    "mm_transforms",
]

# -----------------------------
# Segmentation-specific chain
# -----------------------------

def mm_seg_transforms(dataset, imgsz: int, hyp) -> Compose:
    """Mm seg transforms."""
    # Segmentation-friendly Mosaic + Affine (pre-transform)
    mm_mosaic = MultiModalMosaic(dataset, imgsz=imgsz, p=getattr(hyp, 'mosaic', 0.0))
    affine = RandomPerspective(
        degrees=hyp.degrees,
        translate=hyp.translate,
        scale=hyp.scale,
        shear=hyp.shear,
        perspective=hyp.perspective,
        pre_transform=LetterBox(new_shape=(imgsz, imgsz)),
    )

    pre_transform = Compose([mm_mosaic, affine])

    tfl = [pre_transform]

    # Instance-level Copy-Paste (segmentation-aware), safe for multi-channel
    cp_p = float(getattr(hyp, 'copy_paste', 0.0) or 0.0)
    cp_mode = str(getattr(hyp, 'copy_paste_mode', 'flip'))
    if cp_p > 0.0:
        if cp_mode == 'flip':
            # Insert between Mosaic and Affine for flip mode
            tfl.insert(1, MultiModalCopyPaste(p=cp_p, mode=cp_mode))
            tfl.insert(2, MultiModalSegCleanup())  # post-cleanup
        else:
            # Compose a donor-pre-transform like v8 for mixup mode
            donor_pre = Compose([MultiModalMosaic(dataset, imgsz=imgsz, p=getattr(hyp, 'mosaic', 0.0)), affine])
            tfl.append(MultiModalCopyPaste(dataset=dataset, pre_transform=donor_pre, p=cp_p, mode=cp_mode))
            tfl.append(MultiModalSegCleanup())

    # Async perturb (optional)
    if getattr(hyp, 'mm_async_geo_p', 0.0) > 0.0:
        tfl.append(
            MultiModalAsyncPerturb(
                p=getattr(hyp, 'mm_async_geo_p', 0.0),
                translate_px=tuple(getattr(hyp, 'mm_async_geo_translate_px', [1, 2])),
                rotate_deg=tuple(getattr(hyp, 'mm_async_geo_rotate_deg', [-0.5, 0.5])),
                target=getattr(hyp, 'mm_async_geo_target', 'x'),
                border=getattr(hyp, 'mm_async_geo_border', 114),
            )
        )

    # MixUp after pre_transform
    tfl.append(MultiModalMixUp(dataset, pre_transform=pre_transform, p=getattr(hyp, 'mixup', 0.0)))

    # IR/Depth X-modality non-geo aug (optional, non-spatial; preserve labels)
    x_mod = None
    try:
        x_mod = getattr(dataset, 'x_modality', None)
    except Exception:
        x_mod = None
    if x_mod is None and isinstance(getattr(dataset, 'data', None), dict):
        x_mod = dataset.data.get('x_modality')

    if getattr(hyp, 'mm_ir_aug_enable', False) and x_mod is not None:
        if str(x_mod).lower() in MultiModalIRNonGeoAug._IR_SYNONYMS:
            tfl.append(MultiModalIRNonGeoAug(ops_cfg=getattr(hyp, 'mm_ir_ops_cfg', None)))

    if getattr(hyp, 'mm_depth_aug_enable', False) and x_mod is not None:
        # Depth synonyms defined inside class
        try:
            syn = getattr(MultiModalDepthNonGeoAug, '_DEPTH_SYNONYMS', {"depth", "d"})
        except Exception:
            syn = {"depth"}
        if str(x_mod).lower() in syn:
            tfl.append(MultiModalDepthNonGeoAug(ops_cfg=getattr(hyp, 'mm_depth_ops_cfg', None)))

    # Optional modal dropout
    if getattr(hyp, 'mm_modal_dropout_p', 0.0) > 0.0:
        tfl.append(
            MultiModalModalDropout(
                p=getattr(hyp, 'mm_modal_dropout_p', 0.0),
                area=tuple(getattr(hyp, 'mm_modal_dropout_area', [0.02, 0.15])),
                ratio=tuple(getattr(hyp, 'mm_modal_dropout_ratio', [0.5, 2.0])),
                target=getattr(hyp, 'mm_modal_dropout_target', 'x'),
                fill=getattr(hyp, 'mm_modal_dropout_fill', 'zero'),
                fill_const=getattr(hyp, 'mm_modal_dropout_fill_const', 114),
            )
        )

    # RGB-only non-geo
    if getattr(hyp, 'mm_rgb_albu_enable', False):
        tfl.append(MultiModalAlbumentations(p=1.0, cfg=getattr(hyp, 'mm_rgb_albu_cfg', []), target='rgb'))

    # X-only non-geo (optional)
    if getattr(hyp, 'mm_x_non_geo_enable', False):
        tfl.append(MultiModalAlbumentations(p=1.0, cfg=getattr(hyp, 'mm_x_non_geo_cfg', []), target='x'))

    # HSV on RGB
    tfl.append(MultiModalRandomHSV(hgain=hyp.hsv_h, sgain=hyp.hsv_s, vgain=hyp.hsv_v))

    # Flips
    tfl.append(V8RandomFlip(direction="vertical", p=hyp.flipud))
    tfl.append(V8RandomFlip(direction="horizontal", p=hyp.fliplr))

    return Compose(tfl)

__all__ += ["mm_seg_transforms", "MultiModalCopyPaste", "MultiModalSegCleanup"]


# -----------------------------
# MultiModal Copy-Paste & Cleanup
# -----------------------------

from copy import deepcopy
from ultralytics.utils.metrics import bbox_ioa


class MultiModalCopyPaste(BaseMixTransform):
    """
    Segmentation-aware Copy-Paste that is safe for multi-channel (RGB+X) arrays.

    It composites donor instances onto the target using a single-channel binary
    mask derived from polygons, then applies the same replacement across all
    channels. Follows v8 behavior for index sampling and overlap filtering.
    """

    def __init__(self, dataset=None, pre_transform=None, p: float = 0.5, mode: str = "flip") -> None:
        super().__init__(dataset=dataset, pre_transform=pre_transform, p=p)
        assert mode in {"flip", "mixup"}, f"Expected `mode` to be `flip` or `mixup`, but got {mode}."
        self.mode = mode

    def _mix_transform(self, labels: dict) -> dict:
        labels2 = labels["mix_labels"][0]
        return self._transform(labels, labels2)

    def __call__(self, labels: dict) -> dict:
        inst = labels.get("instances")
        if inst is None or len(inst.segments) == 0 or self.p == 0:
            return labels
        if self.mode == "flip":
            return self._transform(labels)

        # donor indices
        indexes = self.get_indexes()
        if isinstance(indexes, int):
            indexes = [indexes]
        mix_labels = [self.dataset.get_image_and_label(i) for i in indexes]
        if self.pre_transform is not None:
            mix_labels = [self.pre_transform(m) for m in mix_labels]
        labels["mix_labels"] = mix_labels
        labels = self._update_label_text(labels)
        labels = self._mix_transform(labels)
        labels.pop("mix_labels", None)
        return labels

    def _transform(self, labels1: dict, labels2: dict = {}) -> dict:
        import cv2
        import numpy as np

        im = labels1["img"]
        H, W = im.shape[:2]
        cls = labels1["cls"]
        inst1 = labels1.pop("instances")
        inst1.convert_bbox(format="xyxy")
        inst1.denormalize(W, H)

        inst2 = labels2.pop("instances", None)
        if inst2 is None:
            inst2 = deepcopy(inst1)
            inst2.fliplr(W)

        # filter donor instances by low IoA overlap
        ioa = bbox_ioa(inst2.bboxes, inst1.bboxes)
        idx = np.nonzero((ioa < 0.30).all(1))[0]
        if idx.size == 0:
            labels1["instances"], labels1["cls"] = inst1, cls
            return labels1

        # sort by max overlap ascending and select p ratio
        sorted_idx = np.argsort(ioa.max(1)[idx])
        idx = idx[sorted_idx]
        n = len(idx)
        take = idx[: max(1, round(self.p * n))]

        # build binary mask from donor polygons
        mask = np.zeros((H, W), dtype=np.uint8)
        if len(inst2.segments):
            for j in take:
                poly = inst2.segments[[j]].astype(np.int32)
                cv2.drawContours(mask, poly, -1, 1, cv2.FILLED)

        # donor image (if provided) else flip target
        donor_img = labels2.get("img", cv2.flip(im, 1))
        if donor_img.ndim == 2:
            donor_img = donor_img[..., None]

        # composite across all channels
        m = mask.astype(bool)
        im[m, :] = donor_img[m, :]

        # concat instances & classes
        from ultralytics.utils.instance import Instances

        cls = np.concatenate((cls, labels2.get("cls", cls)[take]), axis=0)
        new_inst = Instances.concatenate((inst1, inst2[take]), axis=0)
        new_inst.clip(W, H)
        new_inst.remove_zero_area_boxes()

        labels1["img"] = im
        labels1["cls"] = cls
        labels1["instances"] = new_inst
        return labels1


class MultiModalSegCleanup:
    """Cleanup degenerates after copy-paste: clip to image bounds and drop zero-area boxes."""

    def __call__(self, labels: dict) -> dict:
        inst = labels.get("instances", None)
        img = labels.get("img", None)
        if inst is None or img is None:
            return labels
        H, W = img.shape[:2]
        inst.clip(W, H)
        inst.remove_zero_area_boxes()
        labels["instances"] = inst
        return labels
