"""Аугментации: ленивая загрузка подмодулей (PEP 562).

``import fast_ml_tools.ml.augmentations`` не тянет albumentations/cv2 —
подмодули загружаются при первом обращении к имени пайплайна.
"""
_LAZY_ATTRS = {
    "get_imagenet_encoder_augmentation": (
        "fast_ml_tools.ml.augmentations.for_imagenet_encoder",
        "get_imagenet_encoder_augmentation"),
    "get_lungs_imagenet_encoder_augmentation": (
        "fast_ml_tools.ml.augmentations.for_imagenet_encoder",
        "get_lungs_imagenet_encoder_augmentation"),
    "get_grayscale_imagenet_augmentation": (
        "fast_ml_tools.ml.augmentations.for_imagenet_encoder",
        "get_grayscale_imagenet_augmentation"),
    "get_manga_panel_bubble_augmentation": (
        "fast_ml_tools.ml.augmentations.for_imagenet_encoder",
        "get_manga_panel_bubble_augmentation"),
    "get_classification_augmentation": (
        "fast_ml_tools.ml.augmentations.for_classification",
        "get_classification_augmentation"),
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    """Ленивая загрузка пайплайнов аугментаций (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'fast_ml_tools.ml.augmentations' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
