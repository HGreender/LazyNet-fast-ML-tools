"""Датасеты: ленивая загрузка подмодулей (PEP 562).

``import lazyvision.ml.datasets`` не тянет torch/cv2 — подмодули загружаются
при первом обращении к имени (``MultiDirsDataset``, ``ClassDirsDataset``, ...),
по тому же принципу, что и в ``lazyvision/__init__.py``.
"""
_LAZY_ATTRS = {
    "TiledPairsDataset": ("lazyvision.ml.datasets.base", "TiledPairsDataset"),
    "InferenceDataset": ("lazyvision.ml.datasets.datasets", "InferenceDataset"),
    "MultiDirsDataset": ("lazyvision.ml.datasets.datasets", "MultiDirsDataset"),
    "MultiDirsDatasetFromSamples": (
        "lazyvision.ml.datasets.datasets", "MultiDirsDatasetFromSamples"),
    "CropWeightedSampler": ("lazyvision.ml.datasets.samplers", "CropWeightedSampler"),
    "create_weighted_sampler": (
        "lazyvision.ml.datasets.samplers", "create_weighted_sampler"),
    "create_train_val_datasets_from_multiple_dirs": (
        "lazyvision.ml.datasets.split", "create_train_val_datasets_from_multiple_dirs"),
    "ClassDirsDataset": ("lazyvision.ml.datasets.classification", "ClassDirsDataset"),
    "coco_to_mask_pairs": ("lazyvision.ml.datasets.coco", "coco_to_mask_pairs"),
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    """Ленивая загрузка датасетов (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(f"module 'lazyvision.ml.datasets' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
