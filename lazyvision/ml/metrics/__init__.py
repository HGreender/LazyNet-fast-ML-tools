"""Метрики сегментации: ленивая загрузка подмодулей (PEP 562).

``import lazyvision.ml.metrics`` не тянет torchmetrics — подмодули
загружаются при первом обращении к имени.
"""
_LAZY_ATTRS = {
    "SegmentationMAP": ("lazyvision.ml.metrics.segmentation", "SegmentationMAP"),
    "get_segmentation_metrics": (
        "lazyvision.ml.metrics.segmentation", "get_segmentation_metrics"),
    "make_metric_updater": (
        "lazyvision.ml.metrics.segmentation", "make_metric_updater"),
    "masks_to_coco_detection": (
        "lazyvision.ml.metrics.segmentation", "masks_to_coco_detection"),
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    """Ленивая загрузка метрик (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'lazyvision.ml.metrics' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
