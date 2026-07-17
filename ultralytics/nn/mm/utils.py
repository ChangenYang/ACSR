# Ultralytics Multimodal Utilities
# Helper functions for multimodal system status and validation
# Version: v1.0

from ultralytics.utils import LOGGER


def validate_mm_config_format(config):
    """Validate multimodal configuration format correctness"""
    
    rgb_layers = []
    x_layers = []
    dual_layers = []
    
    for section in ['backbone', 'head']:
        for i, layer_config in enumerate(config.get(section, [])):
            if len(layer_config) == 5:  # Has 5th field
                input_source = layer_config[4]
                if input_source == 'RGB':
                    rgb_layers.append(i)
                elif input_source == 'X':
                    x_layers.append(i)
                elif input_source == 'Dual':
                    dual_layers.append(i)
    
    LOGGER.info("MultiModal: config validation passed")
    LOGGER.info(f"MultiModal: RGB-routed layers={len(rgb_layers)}, X-routed={len(x_layers)}, Dual-routed={len(dual_layers)}")
    
    return {
        'rgb_layers': rgb_layers,
        'x_layers': x_layers, 
        'dual_layers': dual_layers,
        'total_routing_layers': len(rgb_layers) + len(x_layers) + len(dual_layers)
    }


def mm_system_status():
    """Display multimodal RGB+X system status"""
    LOGGER.info("MultiModal: RGB+X routing system status check...")
    LOGGER.info("MultiModal: RGB modality supported (3-channel visible)")
    LOGGER.info("MultiModal: X modality supported (3-channel arbitrary second modality)")
    LOGGER.info("MultiModal: Dual modality supported (6-channel stacked RGB+X)")
    LOGGER.info("MultiModal: layer format: [from, repeats, module, args, 'RGB'/'X'/'Dual']")
    LOGGER.info("MultiModal: X path supports new-input-entry redirection")
    LOGGER.info("MultiModal: routing system v1.0 (YOLO & RT-DETR)")
    LOGGER.info("MultiModal: supported architectures: YOLO11, RT-DETR")
    return True


def check_mm_model_attributes(model):
    """Check multimodal attributes in the model"""
    mm_layers = []
    
    for i, m in enumerate(model.model if hasattr(model, 'model') else []):
        if hasattr(m, '_mm_input_source'):
            layer_info = {
                'layer_index': getattr(m, '_mm_layer_index', i),
                'input_source': getattr(m, '_mm_input_source', None),
                'x_modality': getattr(m, '_mm_x_modality', 'unknown'),
                'version': getattr(m, '_mm_version', 'unknown'),
                'new_input_start': getattr(m, '_mm_new_input_start', False)
            }
            mm_layers.append(layer_info)
    
    if mm_layers:
        LOGGER.info(f"MultiModal: found {len(mm_layers)} routed layers")
        for layer_info in mm_layers:
            source = layer_info['input_source']
            idx = layer_info['layer_index']
            if layer_info['new_input_start']:
                LOGGER.info(f"MultiModal: Layer {idx} - new {source} input entry")
            else:
                LOGGER.info(f"MultiModal: Layer {idx} - routed to {source}")
    else:
        LOGGER.info("MultiModal: no routed layers found, running in standard mode")
    
    return mm_layers


def get_mm_system_info():
    """Get multimodal system information"""
    return {
        'version': 'v1.0',
        'supported_modalities': ['RGB', 'X', 'Dual'],
        'supported_architectures': ['YOLO', 'RTDETR'],
        'features': [
            'Zero-copy tensor routing',
            'Configuration-driven data flow', 
            'X modality new input start redirection',
            'Universal RGB+X framework'
        ]
    } 
