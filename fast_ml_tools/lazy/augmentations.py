"""ЛЕГАСИ-shim: модуль переехал в ``fast_ml_tools.tasks.segmentation.augmentations``."""
from fast_ml_tools.tasks.segmentation.augmentations import (  # noqa: F401 (реэкспорт для совместимости)
    _check_augmentation_channels,
    _norm_from_augmentation,
    build_augmentations,
    identity_collate,
    resolve_augmentation,
)
