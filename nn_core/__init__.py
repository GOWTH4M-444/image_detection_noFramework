"""Pure-math multi-task neural network package (zero ML frameworks)."""

from .clip_numpy import (
    DEFAULT_CLIP_LABELS,
    PureNumpyCLIP,
    PurePythonCLIPTokenizer,
    generate_clip_crops,
    preprocess_clip_224,
)
from .hybrid_head import PureMathHybridDetector, spatial_7x7_summary
from .model import MultiTaskVisionModel
from .optimizers import Adam, SGDMomentum, SGD, compute_annealed_lr
from .resnet_numpy import PureNumpyResNet18, generate_image_crops, preprocess_224

__all__ = [
    "MultiTaskVisionModel",
    "PureNumpyResNet18",
    "PureNumpyCLIP",
    "PurePythonCLIPTokenizer",
    "DEFAULT_CLIP_LABELS",
    "PureMathHybridDetector",
    "preprocess_224",
    "preprocess_clip_224",
    "generate_image_crops",
    "generate_clip_crops",
    "spatial_7x7_summary",
    "SGD",
    "SGDMomentum",
    "Adam",
    "compute_annealed_lr",
]
