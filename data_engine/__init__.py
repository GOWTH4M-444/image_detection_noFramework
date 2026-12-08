"""Stage 1 data standardization, vocabulary indexing, foreground estimation, and datasets."""

from .foreground import (
    build_grounded_caption,
    classify_rgb_color,
    describe_cam_region,
    estimate_foreground_bbox_and_attrs,
)
from .preprocessing import (
    IMAGE_SIZE,
    decode_base64_image,
    encode_rgb_to_base64,
    normalize_bbox,
    preprocess_pil_image,
    preprocess_rgb_array,
)
from .real_dataset import CIFAR10_CLASSES, CustomVisionDataset, DetectionSample
from .synthetic import SCENE_CLASSES, SyntheticDataset, generate_scene_sample
from .vocabulary import END_TOKEN, PAD_TOKEN, START_TOKEN, UNK_TOKEN, Vocabulary

__all__ = [
    "IMAGE_SIZE",
    "PAD_TOKEN",
    "START_TOKEN",
    "END_TOKEN",
    "UNK_TOKEN",
    "Vocabulary",
    "SCENE_CLASSES",
    "CIFAR10_CLASSES",
    "CustomVisionDataset",
    "DetectionSample",
    "SyntheticDataset",
    "generate_scene_sample",
    "estimate_foreground_bbox_and_attrs",
    "describe_cam_region",
    "build_grounded_caption",
    "classify_rgb_color",
    "preprocess_pil_image",
    "preprocess_rgb_array",
    "normalize_bbox",
    "decode_base64_image",
    "encode_rgb_to_base64",
]
