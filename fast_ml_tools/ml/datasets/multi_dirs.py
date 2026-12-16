"""Совместимость: историческое имя модуля датасетов сегментации.

Модуль декомпозирован на связные подмодули пакета ``fast_ml_tools.ml.datasets``:

- ``pairing.py``   — сбор пар «изображение-маска» из папок;
- ``crops.py``     — генерация тайлов/кропов и подготовка сэмплов;
- ``base.py``      — ``TiledPairsDataset`` (общий датасет с тайлингом);
- ``datasets.py``  — ``MultiDirsDataset`` / ``MultiDirsDatasetFromSamples`` /
                     ``InferenceDataset``;
- ``samplers.py``  — ``CropWeightedSampler`` / ``create_weighted_sampler``;
- ``split.py``     — ``create_train_val_datasets_from_multiple_dirs``.

Этот модуль оставлен как shim реэкспортов: старый код и тесты, импортирующие
``fast_ml_tools.ml.datasets.multi_dirs``, продолжают работать без изменений.
"""
from fast_ml_tools.ml.datasets.base import TiledPairsDataset
from fast_ml_tools.ml.datasets.crops import (
    build_random_crops,
    build_tile_samples,
    mask_boxes,
    prepare_sample,
)
from fast_ml_tools.ml.datasets.datasets import (
    InferenceDataset,
    MultiDirsDataset,
    MultiDirsDatasetFromSamples,
)
from fast_ml_tools.ml.datasets.pairing import (
    find_mask_file,
    normalize_mask_suffix,
)
from fast_ml_tools.ml.datasets.samplers import CropWeightedSampler, create_weighted_sampler
from fast_ml_tools.ml.datasets.split import create_train_val_datasets_from_multiple_dirs

# Исторические приватные имена (старые внутренности multi_dirs.py) —
# реэкспортируются как алиасы для кода, который их использовал
_build_tile_samples = build_tile_samples
_build_random_crops = build_random_crops
_mask_boxes = mask_boxes
_prepare_sample = prepare_sample
_normalize_mask_suffix = normalize_mask_suffix
_find_mask_file = find_mask_file

__all__ = [
    "CropWeightedSampler",
    "InferenceDataset",
    "MultiDirsDataset",
    "MultiDirsDatasetFromSamples",
    "TiledPairsDataset",
    "create_train_val_datasets_from_multiple_dirs",
    "create_weighted_sampler",
]
