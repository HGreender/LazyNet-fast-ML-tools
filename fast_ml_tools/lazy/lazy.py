"""ЛЕГАСИ-shim: модуль переехал в ``fast_ml_tools.tasks.segmentation.net``.

Реэкспорт для обратной совместимости — старый код продолжает работать
без изменений. Новый код должен импортировать из
``fast_ml_tools.tasks.segmentation``.
"""
from fast_ml_tools.tasks.segmentation.augmentations import (  # noqa: F401 (реэкспорт для совместимости)
    _check_augmentation_channels,
    _norm_from_augmentation,
    build_augmentations,
    identity_collate,
    resolve_augmentation,
)
from fast_ml_tools.tasks.segmentation.inference import InferenceMixin  # noqa: F401
from fast_ml_tools.tasks.segmentation.net import LazyNet, SegmentationNet  # noqa: F401
from fast_ml_tools.tasks.segmentation.onnx import OnnxExportMixin  # noqa: F401
