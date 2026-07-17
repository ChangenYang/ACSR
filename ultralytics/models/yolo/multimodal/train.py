# Ultralytics YOLO 🚀, AGPL-3.0 license

import torch
from copy import copy

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.data.build import build_yolo_dataset, build_dataloader
from ultralytics.utils import LOGGER, DEFAULT_CFG, RANK
from ultralytics.nn.tasks import DetectionModel
from ultralytics.data.dataset import YOLOMultiModalImageDataset
from ultralytics.utils.torch_utils import de_parallel, compute_model_gflops
from ultralytics.utils.patches import torch_load


class MultiModalDetectionTrainer(DetectionTrainer):
    """Detection trainer for dual-stream RGB+X models.

    Extends DetectionTrainer with config-driven modality routing (via the
    5th YAML layer field: 'RGB', 'X' or 'Dual'), multimodal dataset
    construction, and single-modality fallback training (modality=rgb|x)."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        """Init."""
        if overrides is None:
            overrides = {}
        overrides["task"] = "detect"
        super().__init__(cfg, overrides, _callbacks)
        
        # Modality validation is handled by cfg system, no local validation needed
        self.modality = getattr(self.args, 'modality', None)
        
        # Initialize modality-specific attributes
        self.is_dual_modal = self.modality is None
        self.is_single_modal = self.modality is not None

        # Initialize logging control flags
        self._multimodal_config_logged = False

        # Log initialization with modality information
        if self.modality:
            LOGGER.info(f"MultiModalDetectionTrainer init - single-modality mode: {self.modality}-only")
        else:
            LOGGER.info("MultiModalDetectionTrainer init - dual-modality mode")

    def get_validator(self):
        """Get validator."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return DetectionValidator(
            self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks
        )

    def get_model(self, cfg: str | dict | None = None, weights: str | None = None, verbose: bool = True):
        """Get model."""
        model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        try:
            imgsz = int(getattr(self.args, 'imgsz', 640))
            arch_gflops = compute_model_gflops(model, imgsz=imgsz, modality=None, route_aware=False)
            if self.modality:
                route_gflops = compute_model_gflops(model, imgsz=imgsz, modality=self.modality, route_aware=True)
                LOGGER.info(f"GFLOPs (arch): {arch_gflops:.2f} | GFLOPs (route[{self.modality}]): {route_gflops:.2f}")
            else:
                route_gflops = compute_model_gflops(model, imgsz=imgsz, modality=None, route_aware=True)
                LOGGER.info(f"GFLOPs (arch): {arch_gflops:.2f} | GFLOPs (route[dual]): {route_gflops:.2f}")
        except Exception as e:
            LOGGER.warning(f"GFLOPs profiling failed (safe to ignore, does not affect training): {e}")

        return model

    def _parse_multimodal_config(self):
        """Parse multimodal config."""
        if self.modality:
            if self.modality == 'rgb':
                x_modality = self._determine_x_modality_from_data()
                x_modality_path = self._get_x_modality_path(x_modality)
                config = {
                    'models': ['rgb', x_modality],
                    'modalities': {
                        'rgb': 'images',
                        x_modality: x_modality_path
                    }
                }
                LOGGER.info(f"RGB-only training, X modality resolved dynamically: {x_modality}")
            else:
                if self.modality.upper() == 'X':
                    actual_x_modality = self._determine_x_modality_from_data()
                    x_modality_path = self._get_x_modality_path(actual_x_modality)
                    
                    config = {
                        'models': ['rgb', actual_x_modality],
                        'modalities': {
                            'rgb': 'images',
                            actual_x_modality: x_modality_path
                        }
                    }
                    LOGGER.info(f"X-only training: {actual_x_modality}-only (resolved from 'X')")
                else:
                    x_modality_path = self._get_x_modality_path(self.modality)
                    
                    config = {
                        'models': ['rgb', self.modality],
                        'modalities': {
                            'rgb': 'images',
                            self.modality: x_modality_path
                        }
                    }
                    LOGGER.info(f"X-only training: {self.modality}-only")
            
            return config
        
        config = self._get_default_multimodal_config()
        
        if not self.data:
            LOGGER.warning("no data config provided to the trainer, using default multimodal config: rgb+depth")
            return config
        
        if 'modality_used' in self.data:
            models = self.data['modality_used']

            if not isinstance(models, list):
                raise ValueError(f"'modality_used' in data.yaml must be a list, got {type(models)}")

            if len(models) != 2:
                raise ValueError(f"multimodal detection requires exactly 2 modalities, got {len(models)} - {models}")

            if 'rgb' not in models:
                raise ValueError(f"the modality pair must contain 'rgb', got {models}")

            config['models'] = models
            LOGGER.info(f"modality pair read from data.yaml modality_used: {models}")
        elif 'models' in self.data:
            models = self.data['models']

            if not isinstance(models, list):
                raise ValueError(f"'models' in data.yaml must be a list, got {type(models)}")

            if len(models) != 2:
                raise ValueError(f"multimodal detection requires exactly 2 modalities, got {len(models)} - {models}")

            if 'rgb' not in models:
                raise ValueError(f"the modality pair must contain 'rgb', got {models}")

            config['models'] = models
            LOGGER.info(f"modality pair from config: {models}")
        else:
            LOGGER.debug(f"no 'modality_used'/'models' config found, using default pair: {config['models']}")
        
        if 'modality' in self.data:
            modalities = self.data['modality']

            if not isinstance(modalities, dict):
                raise ValueError(f"'modality' in data.yaml must be a dict, got {type(modalities)}")

            for modality in config['models']:
                if modality not in modalities:
                    if modality == 'rgb':
                        modalities[modality] = 'images'
                        LOGGER.debug(f"path for modality '{modality}' not configured, using default: images")
                    else:
                        modalities[modality] = f'images_{modality}'
                        LOGGER.debug(f"path for modality '{modality}' not configured, using default: images_{modality}")

            config['modalities'] = modalities
            LOGGER.info(f"modality path mapping read from data.yaml: {modalities}")
        elif 'modalities' in self.data:
            modalities = self.data['modalities']

            if not isinstance(modalities, dict):
                raise ValueError(f"'modalities' in data.yaml must be a dict, got {type(modalities)}")

            for modality in config['models']:
                if modality not in modalities:
                    if modality == 'rgb':
                        modalities[modality] = 'images'
                        LOGGER.debug(f"path for modality '{modality}' not configured, using default: images")
                    else:
                        modalities[modality] = f'images_{modality}'
                        LOGGER.debug(f"path for modality '{modality}' not configured, using default: images_{modality}")

            config['modalities'] = modalities
            LOGGER.info(f"modality path mapping from config: {modalities}")
        else:
            x_modality = [m for m in config['models'] if m != 'rgb'][0]
            config['modalities']['rgb'] = 'images'
            config['modalities'][x_modality] = f'images_{x_modality}'
            LOGGER.debug(f"no 'modality'/'modalities' config found, generated default mapping: {config['modalities']}")
        
        x_modality = [m for m in config['models'] if m != 'rgb'][0]
        LOGGER.info(f"using user-configured X modality: {x_modality} (config-driven, any modality type)")
        
        return config
    
    def _get_x_modality_path(self, modality_name):
        """Get x modality path."""
        if self.data and 'modality' in self.data:
            modality_paths = self.data['modality']
            if isinstance(modality_paths, dict) and modality_name in modality_paths:
                return modality_paths[modality_name]
        
        if self.data and 'modalities' in self.data:
            modalities = self.data['modalities']
            if isinstance(modalities, dict) and modality_name in modalities:
                return modalities[modality_name]
        
        return f'images_{modality_name}'
    
    def _determine_x_modality_from_data(self):
        """Determine x modality from data."""
        if self.data and 'modality_used' in self.data:
            modality_used = self.data['modality_used']
            if isinstance(modality_used, list) and len(modality_used) >= 2:
                x_modalities = [m for m in modality_used if m != 'rgb']
                if x_modalities:
                    x_modality = x_modalities[0]
                    LOGGER.info(f"X modality read from data.yaml modality_used: {x_modality}")
                    return x_modality

        if self.data and 'models' in self.data:
            models = self.data['models']
            if isinstance(models, list) and len(models) >= 2:
                x_modalities = [m for m in models if m != 'rgb']
                if x_modalities:
                    x_modality = x_modalities[0]
                    LOGGER.info(f"X modality read from data config: {x_modality}")
                    return x_modality
        
        if self.data and 'modality' in self.data:
            modality = self.data['modality']
            if isinstance(modality, dict):
                x_modalities = [k for k in modality.keys() if k != 'rgb']
                if x_modalities:
                    x_modality = x_modalities[0]
                    LOGGER.info(f"X modality inferred from data.yaml modality mapping: {x_modality}")
                    return x_modality

        if self.data and 'modalities' in self.data:
            modalities = self.data['modalities']
            if isinstance(modalities, dict):
                x_modalities = [k for k in modalities.keys() if k != 'rgb']
                if x_modalities:
                    x_modality = x_modalities[0]
                    LOGGER.info(f"X modality inferred from modalities mapping: {x_modality}")
                    return x_modality

        if self.data and 'path' in self.data:
            try:
                import os
                data_path = self.data['path']
                if os.path.exists(data_path):
                    for item in os.listdir(data_path):
                        if item.startswith('images_') and item != 'images':
                            x_modality = item.replace('images_', '')
                            LOGGER.info(f"X modality inferred from directory layout: {x_modality}")
                            return x_modality
            except Exception as e:
                LOGGER.debug(f"directory-layout inference failed: {e}")
        
        LOGGER.warning("could not infer X-modality type, defaulting to: depth")
        return 'depth'
    
    def _get_default_multimodal_config(self):
        """Get default multimodal config."""
        if self.data and 'modality_used' in self.data:
            modality_used = self.data['modality_used']
            if isinstance(modality_used, list) and len(modality_used) >= 2:
                LOGGER.info(f"modality pair read from data.yaml: {modality_used}")
                config = {
                    'models': modality_used,
                    'modalities': {}
                }

                if 'modality' in self.data and isinstance(self.data['modality'], dict):
                    modality_paths = self.data['modality']
                    for mod in modality_used:
                        if mod in modality_paths:
                            config['modalities'][mod] = modality_paths[mod]
                        else:
                            config['modalities'][mod] = 'images' if mod == 'rgb' else f'images_{mod}'
                    LOGGER.info(f"path mapping read from data.yaml: {config['modalities']}")
                else:
                    for mod in modality_used:
                        config['modalities'][mod] = 'images' if mod == 'rgb' else f'images_{mod}'
                    LOGGER.info(f"generated default path mapping: {config['modalities']}")

                return config

        if self.data and 'models' in self.data:
            models = self.data['models']
            if isinstance(models, list) and len(models) >= 2:
                LOGGER.info(f"modality pair read from data config: {models}")
                config = {
                    'models': models,
                    'modalities': {
                        'rgb': 'images'
                    }
                }
                for modality in models:
                    if modality != 'rgb':
                        config['modalities'][modality] = f'images_{modality}'
                return config
        
        x_modality = self._determine_x_modality_from_data()
        config = {
            'models': ['rgb', x_modality],
            'modalities': {
                'rgb': 'images',
                x_modality: f'images_{x_modality}'
            }
        }
        LOGGER.info(f"generated default multimodal config: rgb+{x_modality}")
        return config
    
    def _validate_modality_compatibility(self):
        """Validate modality compatibility."""
        if not self.modality:
            return
        
        available_modalities = []
        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            available_modalities = self.multimodal_config.get('models', [])
        elif self.data and 'models' in self.data:
            available_modalities = self.data['models']
        
        if available_modalities:
            if self.modality.upper() == 'X':
                x_modalities = [m for m in available_modalities if m != 'rgb']
                if x_modalities:
                    LOGGER.info(f"modality compatibility check passed: '{self.modality}' maps to {x_modalities[0]}")
                else:
                    raise ValueError(
                        f"the requested modality '{self.modality}' cannot be mapped to a valid X modality. "
                        f"Available modalities: {available_modalities}, but no non-RGB X modality was found."
                    )
            else:
                if self.modality not in available_modalities:
                    raise ValueError(
                        f"the requested modality '{self.modality}' is not in the available list: {available_modalities}. "
                        f"Check the data config or the modality argument."
                    )
                LOGGER.info(f"modality compatibility check passed: {self.modality} is in {available_modalities}")
        else:
            LOGGER.warning(f"cannot verify compatibility of modality '{self.modality}', no modality config found")

    def build_dataset(self, img_path, mode="train", batch=None):
        """Build dataset."""
        self.multimodal_config = self._parse_multimodal_config()

        self._validate_modality_compatibility()

        x_modality = [m for m in self.multimodal_config['models'] if m != 'rgb'][0]
        x_modality_dir = self.multimodal_config['modalities'][x_modality]

        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)

        return build_yolo_dataset(
            self.args,
            img_path,
            batch,
            self.data,
            mode=mode,
            rect=mode == "val",
            stride=gs,
            multi_modal_image=True,
            x_modality=x_modality,
            x_modality_dir=x_modality_dir,
        )

    def get_validator(self):
        """Get validator."""
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"

        from ultralytics.models.yolo.multimodal.val import MultiModalDetectionValidator

        return MultiModalDetectionValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=copy(self.args),
            _callbacks=self.callbacks
        )

    def plot_training_samples(self, batch, ni):
        """Plot training samples."""
        from ultralytics.utils.plotting import plot_images
        from ultralytics.models.utils.multimodal.vis import (
            split_modalities,
            visualize_x_to_3ch,
            concat_side_by_side,
            duplicate_bboxes_for_side_by_side,
            ensure_batch_idx_long,
            resolve_x_modality,
        )

        images = batch["img"]  # [B, 3+Xch, H, W]
        cls = batch["cls"].squeeze(-1)
        bboxes = batch["bboxes"]
        paths = batch["im_file"]

        batch_idx = ensure_batch_idx_long(batch["batch_idx"])
        batch["batch_idx"] = batch_idx

        xch = self.data.get('Xch', 3) if hasattr(self, 'data') and self.data else 3

        rgb_images, x_images = split_modalities(images, xch)

        x_modality = resolve_x_modality(self.modality, getattr(self, 'data', None))

        if self.modality:
            if self.modality == 'rgb':
                plot_images(
                    rgb_images,
                    batch_idx,
                    cls,
                    bboxes,
                    paths=paths,
                    fname=self.save_dir / f"train_batch{ni}_labels_rgb.jpg",
                    on_plot=self.on_plot,
                )
            else:
                x_visual = visualize_x_to_3ch(x_images, colorize=False, x_modality=x_modality)
                plot_images(
                    x_visual,
                    batch_idx,
                    cls,
                    bboxes,
                    paths=[p.replace('.jpg', f'_{x_modality}.jpg') for p in paths],
                    fname=self.save_dir / f"train_batch{ni}_labels_{x_modality}.jpg",
                    on_plot=self.on_plot,
                )
            return

        # 1) RGB
        plot_images(
            rgb_images,
            batch_idx,
            cls,
            bboxes,
            paths=paths,
            fname=self.save_dir / f"train_batch{ni}_labels_rgb.jpg",
            on_plot=self.on_plot,
        )

        x_visual = visualize_x_to_3ch(x_images, colorize=False, x_modality=x_modality)
        plot_images(
            x_visual,
            batch_idx,
            cls,
            bboxes,
            paths=[p.replace('.jpg', f'_{x_modality}.jpg') for p in paths],
            fname=self.save_dir / f"train_batch{ni}_labels_{x_modality}.jpg",
            on_plot=self.on_plot,
        )

        side_by_side_images = concat_side_by_side(rgb_images, x_visual)
        batch_ids_dup, cls_ids_dup, bboxes_dup, _ = duplicate_bboxes_for_side_by_side(
            batch_idx, cls, bboxes, None
        )
        plot_images(
            side_by_side_images,
            batch_ids_dup,
            cls_ids_dup,
            bboxes_dup,
            paths=[p.replace('.jpg', '_multimodal.jpg') for p in paths],
            fname=self.save_dir / f"train_batch{ni}_labels_multimodal.jpg",
            on_plot=self.on_plot,
        )

    def plot_metrics(self):
        """Plot metrics."""
        super().plot_metrics()

        LOGGER.info("multimodal training metric plots saved")
    
    def get_model(self, cfg=None, weights=None, verbose=True):
        """Get model."""
        from ultralytics.nn.tasks import DetectionModel
        from ultralytics.utils import RANK
        
        if self.is_dual_modal:
            x_channels = self.data.get('Xch', 3)
            channels = 3 + x_channels  # RGB(3) + X(Xch)
            if verbose and RANK in {-1, 0}:
                LOGGER.info(f"Multimodal model init: RGB(3ch) + X({x_channels}ch) = {channels}ch total input")
        else:
            channels = 3
            if verbose and RANK in {-1, 0}:
                LOGGER.info(f"Single-modality model init: {self.modality or 'RGB'}(3ch)")
        
        cfg_dict = None
        if isinstance(cfg, str):
            try:
                from ultralytics.nn.tasks import yaml_model_load
                cfg_dict = yaml_model_load(cfg)
            except Exception:
                cfg_dict = None
        elif isinstance(cfg, dict):
            from copy import deepcopy
            cfg_dict = deepcopy(cfg)

        if cfg_dict is not None:
            cfg_dict['dataset_config'] = dict(self.data)
            model = DetectionModel(cfg_dict, nc=self.data["nc"], ch=channels, verbose=verbose and RANK == -1)
        else:
            model = DetectionModel(cfg, nc=self.data["nc"], ch=channels, verbose=verbose and RANK == -1)
        
        if hasattr(model, 'multimodal_router') and model.multimodal_router:
            model.multimodal_router.update_dataset_config(self.data)
            if verbose and RANK in {-1, 0}:
                LOGGER.info(f"MultiModalRouter dataset config updated, Xch={self.data.get('Xch', 3)}")
        if hasattr(model, 'mm_router') and model.mm_router and self.modality:
            model.mm_router.set_runtime_params(
                self.modality,
                strategy=getattr(self.args, 'ablation_strategy', None),
                seed=getattr(self.args, 'seed', None),
            )
        
        if weights:
            model.load(weights)
        
        return model

    def save_model(self):
        """Save model."""
        super().save_model()

        if hasattr(self, 'multimodal_config'):
            ckpt = torch_load(self.last, map_location='cpu')
            ckpt['multimodal_config'] = self.multimodal_config
            ckpt['modality'] = self.modality
            torch.save(ckpt, self.last)

            if self.best.exists():
                ckpt_best = torch_load(self.best, map_location='cpu')
                ckpt_best['multimodal_config'] = self.multimodal_config
                ckpt_best['modality'] = self.modality
                torch.save(ckpt_best, self.best)

    def final_eval(self):
        """Final eval."""
        super().final_eval()

        if hasattr(self, 'multimodal_config') and self.multimodal_config:
            x_modality = [m for m in self.multimodal_config['models'] if m != 'rgb'][0]
            if self.modality:
                LOGGER.info(f"Final evaluation done - single-modality training: {self.modality}-only")
            else:
                LOGGER.info(f"Final evaluation done - dual-modality training: RGB+{x_modality}")
        else:
            LOGGER.info("Final evaluation done - multimodal training")
