"""Vis utilities."""

import torch
import numpy as np
import cv2
from typing import Tuple, Optional, Union, Any
from ultralytics.utils import LOGGER
from typing import Optional


def split_modalities(images: torch.Tensor, xch: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split modalities."""
    total_channels = 3 + xch
    if images.shape[1] != total_channels:
        LOGGER.warning(f"expected {total_channels} channels but received {images.shape[1]}")
        
    rgb_images = images[:, :3, :, :]
    x_images = images[:, 3:3+xch, :, :]
    
    return rgb_images, x_images


def visualize_x_to_3ch(x: torch.Tensor, colorize: bool = False, x_modality: str = 'depth') -> torch.Tensor:
    """Visualize x to 3ch."""
    original_device = x.device
    
    if x.shape[1] == 1:
        single_channel = x[:, 0:1, :, :]
        
        if colorize:
            colorized_images = []
            for i in range(single_channel.shape[0]):
                img_np = single_channel[i, 0].cpu().numpy()
                
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                
                if x_modality in ['depth']:
                    colormap = cv2.COLORMAP_VIRIDIS
                elif x_modality in ['thermal', 'infrared', 'ir']:
                    colormap = cv2.COLORMAP_INFERNO
                else:
                    colormap = cv2.COLORMAP_JET
                    
                colored_img = cv2.applyColorMap(img_np, colormap)
                colored_img = cv2.cvtColor(colored_img, cv2.COLOR_BGR2RGB)
                
                colored_tensor = torch.from_numpy(colored_img.transpose(2, 0, 1)).float().to(original_device)
                if colored_tensor.max() > 1.0:
                    colored_tensor /= 255.0
                    
                colorized_images.append(colored_tensor)
            
            return torch.stack(colorized_images)
        else:
            return single_channel.repeat(1, 3, 1, 1)
    
    elif x.shape[1] == 3:
        return x.to(original_device)
    
    else:
        if x.shape[1] >= 3:
            return x[:, :3, :, :].to(original_device)
        else:
            first_channel = x[:, 0:1, :, :]
            return first_channel.repeat(1, 3, 1, 1).to(original_device)


def concat_side_by_side(rgb: torch.Tensor, x3: torch.Tensor) -> torch.Tensor:
    """Concat side by side."""
    if rgb.device != x3.device:
        x3 = x3.to(rgb.device)
    
    side_by_side = torch.cat([rgb, x3], dim=3)
    
    return side_by_side


def to_norm_xywh_for_plot(batch_ids, cls_ids, boxes_xywh_px, confs, img_hw: Tuple[int, int]) -> tuple:
    """To norm xywh for plot."""
    H, W = img_hw
    
    if isinstance(boxes_xywh_px, torch.Tensor):
        boxes_norm = boxes_xywh_px.clone().float()
    else:
        boxes_norm = torch.tensor(boxes_xywh_px, dtype=torch.float32)
    
    if boxes_norm.numel() > 0:
        boxes_norm[:, 0] /= W  # x
        boxes_norm[:, 1] /= H  # y
        boxes_norm[:, 2] /= W  # w
        boxes_norm[:, 3] /= H  # h
    
    return batch_ids, cls_ids, boxes_norm, confs


def duplicate_bboxes_for_side_by_side(batch_ids, cls_ids, bboxes_xywh_norm, confs=None):
    """Duplicate bboxes for side by side."""
    if bboxes_xywh_norm is None or (hasattr(bboxes_xywh_norm, 'numel') and bboxes_xywh_norm.numel() == 0):
        return batch_ids, cls_ids, bboxes_xywh_norm, confs
    if isinstance(bboxes_xywh_norm, np.ndarray) and bboxes_xywh_norm.size == 0:
        return batch_ids, cls_ids, bboxes_xywh_norm, confs
    
    is_torch = isinstance(bboxes_xywh_norm, torch.Tensor)
    
    if is_torch:
        device = bboxes_xywh_norm.device
        if batch_ids is not None and not isinstance(batch_ids, torch.Tensor):
            batch_ids = torch.as_tensor(batch_ids, device=device, dtype=torch.long)
        if cls_ids is not None and not isinstance(cls_ids, torch.Tensor):
            cls_ids = torch.as_tensor(cls_ids, device=device, dtype=torch.long)
        if confs is not None and not isinstance(confs, torch.Tensor):
            confs = torch.as_tensor(confs, device=device, dtype=torch.float32)
        if bboxes_xywh_norm.numel() > 0:
            is_norm = bboxes_xywh_norm[:, :4].max() <= 1.1
            if not is_norm:
                LOGGER.warning("duplicate_bboxes_for_side_by_side: input should be normalized coords (0~1)")
        
        device = bboxes_xywh_norm.device
        if batch_ids is not None and not isinstance(batch_ids, torch.Tensor):
            batch_ids = torch.as_tensor(batch_ids, device=device, dtype=torch.long)
        if cls_ids is not None and not isinstance(cls_ids, torch.Tensor):
            cls_ids = torch.as_tensor(cls_ids, device=device, dtype=torch.long)
        if confs is not None and not isinstance(confs, torch.Tensor):
            confs = torch.as_tensor(confs, device=device, dtype=torch.float32)
        
        left_bboxes = bboxes_xywh_norm.clone()
        right_bboxes = bboxes_xywh_norm.clone()
        
        left_bboxes[:, 0] *= 0.5
        left_bboxes[:, 2] *= 0.5
        
        right_bboxes[:, 0] = right_bboxes[:, 0] * 0.5 + 0.5
        right_bboxes[:, 2] *= 0.5
        
        left_bboxes = clip_boxes_norm_xywh(left_bboxes, x_min=0.0, x_max=0.5, y_min=0.0, y_max=1.0)
        right_bboxes = clip_boxes_norm_xywh(right_bboxes, x_min=0.5, x_max=1.0, y_min=0.0, y_max=1.0)

        bboxes_dup = torch.cat([left_bboxes, right_bboxes], dim=0)
        
        batch_ids_dup = torch.cat([batch_ids, batch_ids], dim=0) if batch_ids is not None else None
        cls_ids_dup = torch.cat([cls_ids, cls_ids], dim=0) if cls_ids is not None else None
        confs_dup = torch.cat([confs, confs], dim=0) if confs is not None else None
        
    else:  # numpy
        if bboxes_xywh_norm.size > 0:
            is_norm = bboxes_xywh_norm[:, :4].max() <= 1.1
            if not is_norm:
                LOGGER.warning("duplicate_bboxes_for_side_by_side: input should be normalized coords (0~1)")
        
        left_bboxes = bboxes_xywh_norm.copy()
        right_bboxes = bboxes_xywh_norm.copy()
        
        left_bboxes[:, 0] *= 0.5
        left_bboxes[:, 2] *= 0.5
        
        right_bboxes[:, 0] = right_bboxes[:, 0] * 0.5 + 0.5
        right_bboxes[:, 2] *= 0.5
        
        left_bboxes = clip_boxes_norm_xywh(left_bboxes, x_min=0.0, x_max=0.5, y_min=0.0, y_max=1.0)
        right_bboxes = clip_boxes_norm_xywh(right_bboxes, x_min=0.5, x_max=1.0, y_min=0.0, y_max=1.0)

        bboxes_dup = np.concatenate([left_bboxes, right_bboxes], axis=0)
        
        batch_ids_dup = np.concatenate([batch_ids, batch_ids], axis=0) if batch_ids is not None else None
        cls_ids_dup = np.concatenate([cls_ids, cls_ids], axis=0) if cls_ids is not None else None
        confs_dup = np.concatenate([confs, confs], axis=0) if confs is not None else None
    
    return batch_ids_dup, cls_ids_dup, bboxes_dup, confs_dup


def _xywh_to_xyxy(data, is_torch: bool):
    """Convert normalized xywh to normalized xyxy for torch or numpy arrays."""
    if is_torch:
        x, y, w, h = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        x1 = x - w / 2.0
        y1 = y - h / 2.0
        x2 = x + w / 2.0
        y2 = y + h / 2.0
        return torch.stack([x1, y1, x2, y2], dim=1)
    else:
        x1 = data[:, 0] - data[:, 2] / 2.0
        y1 = data[:, 1] - data[:, 3] / 2.0
        x2 = data[:, 0] + data[:, 2] / 2.0
        y2 = data[:, 1] + data[:, 3] / 2.0
        return np.stack([x1, y1, x2, y2], axis=1)


def _xyxy_to_xywh(data, is_torch: bool):
    """Convert normalized xyxy to normalized xywh for torch or numpy arrays."""
    if is_torch:
        x1, y1, x2, y2 = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        w = torch.clamp(x2 - x1, min=0.0)
        h = torch.clamp(y2 - y1, min=0.0)
        x = x1 + w / 2.0
        y = y1 + h / 2.0
        return torch.stack([x, y, w, h], dim=1)
    else:
        x1, y1, x2, y2 = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        w = np.clip(x2 - x1, 0.0, None)
        h = np.clip(y2 - y1, 0.0, None)
        x = x1 + w / 2.0
        y = y1 + h / 2.0
        return np.stack([x, y, w, h], axis=1)


def clip_boxes_norm_xywh(
    bboxes_xywh_norm: Optional[Union[torch.Tensor, np.ndarray]],
    x_min: float = 0.0,
    x_max: float = 1.0,
    y_min: float = 0.0,
    y_max: float = 1.0,
):
    """Clip boxes norm xywh."""
    if bboxes_xywh_norm is None:
        return bboxes_xywh_norm

    if isinstance(bboxes_xywh_norm, torch.Tensor):
        if bboxes_xywh_norm.numel() == 0:
            return bboxes_xywh_norm
        xyxy = _xywh_to_xyxy(bboxes_xywh_norm, is_torch=True)
        xyxy[:, 0] = torch.clamp(xyxy[:, 0], min=x_min, max=x_max)
        xyxy[:, 2] = torch.clamp(xyxy[:, 2], min=x_min, max=x_max)
        xyxy[:, 1] = torch.clamp(xyxy[:, 1], min=y_min, max=y_max)
        xyxy[:, 3] = torch.clamp(xyxy[:, 3], min=y_min, max=y_max)
        xyxy[:, 2] = torch.maximum(xyxy[:, 2], xyxy[:, 0])
        xyxy[:, 3] = torch.maximum(xyxy[:, 3], xyxy[:, 1])
        return _xyxy_to_xywh(xyxy, is_torch=True)
    elif isinstance(bboxes_xywh_norm, np.ndarray):
        if bboxes_xywh_norm.size == 0:
            return bboxes_xywh_norm
        xyxy = _xywh_to_xyxy(bboxes_xywh_norm, is_torch=False)
        xyxy[:, 0] = np.clip(xyxy[:, 0], x_min, x_max)
        xyxy[:, 2] = np.clip(xyxy[:, 2], x_min, x_max)
        xyxy[:, 1] = np.clip(xyxy[:, 1], y_min, y_max)
        xyxy[:, 3] = np.clip(xyxy[:, 3], y_min, y_max)
        xyxy[:, 2] = np.maximum(xyxy[:, 2], xyxy[:, 0])
        xyxy[:, 3] = np.maximum(xyxy[:, 3], xyxy[:, 1])
        return _xyxy_to_xywh(xyxy, is_torch=False)
    else:
        LOGGER.warning(f"clip_boxes_norm_xywh: unknown bboxes type {type(bboxes_xywh_norm)}")
        return bboxes_xywh_norm


def adjust_bboxes_for_side_by_side(bboxes_xywh_norm) -> Any:
    """Adjust bboxes for side by side."""
    if bboxes_xywh_norm is None:
        return bboxes_xywh_norm
    
    if isinstance(bboxes_xywh_norm, torch.Tensor):
        if bboxes_xywh_norm.numel() == 0:
            return bboxes_xywh_norm
            
        is_norm = bboxes_xywh_norm[:, :4].max() <= 1.1
        
        adjusted_bboxes = bboxes_xywh_norm.clone()
        
        if is_norm:
            adjusted_bboxes[:, 0] *= 0.5
            adjusted_bboxes[:, 2] *= 0.5
            
        return adjusted_bboxes
        
    elif isinstance(bboxes_xywh_norm, np.ndarray):
        if bboxes_xywh_norm.size == 0:
            return bboxes_xywh_norm
            
        is_norm = bboxes_xywh_norm[:, :4].max() <= 1.1
        
        adjusted_bboxes = bboxes_xywh_norm.copy()
        
        if is_norm:
            adjusted_bboxes[:, 0] *= 0.5
            adjusted_bboxes[:, 2] *= 0.5
            
        return adjusted_bboxes
        
    else:
        LOGGER.warning(f"adjust_bboxes_for_side_by_side: unknown bboxes type {type(bboxes_xywh_norm)}")
        return bboxes_xywh_norm


def ensure_batch_idx_long(batch_idx) -> torch.Tensor:
    """Ensure batch idx long."""
    if isinstance(batch_idx, torch.Tensor):
        return batch_idx.long()
    else:
        return torch.tensor(batch_idx, dtype=torch.long)


def resolve_x_modality(modality_param: Optional[str], data: Optional[dict]) -> str:
    """Resolve x modality."""
    if data and 'modality_used' in data:
        modality_used = data['modality_used']
        if isinstance(modality_used, list) and len(modality_used) >= 2:
            x_modalities = [m for m in modality_used if m != 'rgb']
            if x_modalities:
                return x_modalities[0]

    if data and 'models' in data:
        models = data['models']
        if isinstance(models, list) and len(models) >= 2:
            x_modalities = [m for m in models if m != 'rgb']
            if x_modalities:
                return x_modalities[0]

    if data and 'modality' in data:
        modality = data['modality']
        if isinstance(modality, dict):
            x_modalities = [k for k in modality.keys() if k != 'rgb']
            if x_modalities:
                return x_modalities[0]

    if modality_param and modality_param != 'rgb':
        if modality_param.upper() == 'X':
            return 'depth'
        return modality_param

    LOGGER.warning("could not resolve X-modality type, defaulting to: depth")
    return 'depth'


def get_x_modality_path(modality_name: str, data: Optional[dict]) -> str:
    """Get x modality path."""
    if data and 'modality' in data:
        modality_paths = data['modality']
        if isinstance(modality_paths, dict) and modality_name in modality_paths:
            return modality_paths[modality_name]
    
    if data and 'modalities' in data:
        modalities = data['modalities']
        if isinstance(modalities, dict) and modality_name in modalities:
            return modalities[modality_name]
    
    return f'images_{modality_name}'
