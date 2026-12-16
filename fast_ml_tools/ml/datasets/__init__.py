"""Датасеты: ленивая загрузка подмодулей (PEP 562).

``import fast_ml_tools.ml.datasets`` не тянет torch/cv2 — подмодули загружаются
при первом обращении к имени (``MultiDirsDataset``, ``ClassDirsDataset``, ...),
по тому же принципу, что и в ``fast_ml_tools/__init__.py``.
"""
_LAZY_ATTRS = {
    "TiledPairsDataset": ("fast_ml_tools.ml.datasets.base", "TiledPairsDataset"),
    "InferenceDataset": ("fast_ml_tools.ml.datasets.datasets", "InferenceDataset"),
    "MultiDirsDataset": ("fast_ml_tools.ml.datasets.datasets", "MultiDirsDataset"),
    "MultiDirsDatasetFromSamples": (
        "fast_ml_tools.ml.datasets.datasets", "MultiDirsDatasetFromSamples"),
    "CropWeightedSampler": ("fast_ml_tools.ml.datasets.samplers", "CropWeightedSampler"),
    "create_weighted_sampler": (
        "fast_ml_tools.ml.datasets.samplers", "create_weighted_sampler"),
    "create_train_val_datasets_from_multiple_dirs": (
        "fast_ml_tools.ml.datasets.split", "create_train_val_datasets_from_multiple_dirs"),
    "ClassDirsDataset": ("fast_ml_tools.ml.datasets.classification", "ClassDirsDataset"),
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
    raise AttributeError(f"module 'fast_ml_tools.ml.datasets' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
