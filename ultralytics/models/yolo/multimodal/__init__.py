# Ultralytics YOLO 🚀, AGPL-3.0 license

"""Init utilities."""

from .train import MultiModalDetectionTrainer

from .val import MultiModalDetectionValidator

from .cocoval import MultiModalCOCOValidator

from .predict import MultiModalDetectionPredictor

__all__ = [
    'MultiModalDetectionTrainer',
    'MultiModalDetectionValidator',
    'MultiModalCOCOValidator',
    'MultiModalDetectionPredictor',
]

__version__ = '1.0.0'
__author__ = 'Ultralytics MultiModal Team'
__description__ = 'Ultralytics YOLO MultiModal Detection Components'

SUPPORTED_MODALITIES = ['rgb', 'depth', 'thermal', 'ir', 'nir', 'lidar', 'sar']
SUPPORTED_FUSION_TYPES = ['early', 'mid', 'late']
DEFAULT_CHANNELS = 6  # RGB(3) + X(3)

def get_multimodal_info():
    """Get multimodal info."""
    return {
        'version': __version__,
        'author': __author__,
        'description': __description__,
        'supported_modalities': SUPPORTED_MODALITIES,
        'supported_fusion_types': SUPPORTED_FUSION_TYPES,
        'default_channels': DEFAULT_CHANNELS,
        'components': {
            'trainer': 'MultiModalDetectionTrainer',
            'validator': 'MultiModalDetectionValidator',
            'coco_validator': 'MultiModalCOCOValidator',
            'predictor': 'MultiModalDetectionPredictor',
        }
    }

def validate_multimodal_setup():
    """Validate multimodal setup."""
    try:
        assert MultiModalDetectionTrainer is not None
        assert MultiModalDetectionValidator is not None
        assert MultiModalCOCOValidator is not None
        assert MultiModalDetectionPredictor is not None
        
        return True
    except (AssertionError, ImportError) as e:
        print(f"Multimodal component validation failed: {e}")
        return False

if __name__ != '__main__':
    _validation_result = validate_multimodal_setup()
    if not _validation_result:
        import warnings
        warnings.warn("Multimodal component validation failed; some features may be unavailable", UserWarning)
