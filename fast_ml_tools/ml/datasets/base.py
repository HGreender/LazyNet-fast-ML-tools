"""Базовый датасет пар «изображение-маска» с тайлингом/кропами.

Вынесено из ``multi_dirs.py``: ``MultiDirsDataset`` и
``MultiDirsDatasetFromSamples`` имели идентичные ``__len__``/``set_epoch``/
``__getitem__`` и инициализацию тайлинга — общая логика собрана в
:class:`TiledPairsDataset`, наследники отвечают только за источник пар.
"""
from __future__ import annotations

import cv2
import numpy as np
from torch.utils.data import Dataset

from fast_ml_tools.ml.datasets.crops import (
    build_random_crops,
    build_tile_samples,
    prepare_sample,
)
from fast_ml_tools.ml.utils.tiling import crop_tile_padded

__all__ = ["TiledPairsDataset"]


class TiledPairsDataset(Dataset):
    """
    Датасет пар (img_path, mask_path) с поддержкой обучения по тайлам.

    Режимы тайлинга:
      * ``tile_size=None`` — целые изображения;
      * ``tile_mode='grid'`` — сетка перекрывающихся тайлов;
      * ``tile_mode='random'`` — случайные кропы target size, перегенерируемые
        на каждую эпоху через :meth:`set_epoch`.
    """

    def __init__(self, samples: list[tuple[str, str]], augmentation=None,
                 tile_size: int | None = None, tile_stride: int | float | None = None,
                 tile_mode: str = "random",
                 crops_per_page: int = 1,
                 positive_crop_prob: float = 0.5,
                 crop_seed: int = 0,
                 min_pixels_threshold: int = 10):
        """
        Args:
            samples: Список кортежей (img_path, mask_path)
            augmentation: Функция аугментации (опционально)
            tile_size: Сторона тайла для обучения по тайлам (опционально).
            tile_stride: Шаг между тайлами: пиксели или доля в (0, 1] от
                         tile_size; по умолчанию tile_size * 3 // 4.
            tile_mode: 'random' - случайные кропы target size на эпоху (по умолчанию),
                       'grid' - сетка перекрывающихся тайлов.
            crops_per_page: Число кропов на страницу в режиме 'random'.
            positive_crop_prob: Вероятность того, что центр кропа берётся из GT-бабла.
            crop_seed: Seed генерации кропов.
            min_pixels_threshold: Минимум positive-пикселей для positive-кропа.
        """
        self.samples = samples
        self.augmentation = augmentation
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_mode = tile_mode if tile_size else None
        if self.tile_mode not in (None, "random", "grid"):
            raise ValueError(f"tile_mode должен быть 'random' или 'grid', получен {tile_mode}")
        self.crops_per_page = crops_per_page
        self.positive_crop_prob = positive_crop_prob
        self.crop_seed = crop_seed
        self.min_pixels_threshold = min_pixels_threshold
        if self.tile_mode == "random":
            self.crops, self.crop_positive = build_random_crops(
                self.samples, tile_size, crops_per_page, crop_seed, 0,
                min_pixels_threshold, positive_crop_prob)
            self.tile_counts = [crops_per_page] * len(self.samples)
            self.tile_samples = self.crops
        else:
            self.crops, self.crop_positive = None, None
            self.tile_samples, self.tile_counts = build_tile_samples(self.samples, tile_size, tile_stride)

    def __len__(self):
        return len(self.tile_samples)

    def set_epoch(self, epoch: int):
        """Перегенерирует случайные кропы для указанной эпохи (только tile_mode='random')."""
        if self.tile_mode != "random":
            return
        self.crops, self.crop_positive = build_random_crops(
            self.samples, self.tile_size, self.crops_per_page, self.crop_seed, epoch,
            self.min_pixels_threshold, self.positive_crop_prob)
        self.tile_samples = self.crops

    def __getitem__(self, idx):
        if self.tile_mode == "random":
            img_path, mask_path, y0, x0 = self.crops[idx]
        else:
            img_path, mask_path, y0, x0 = self.tile_samples[idx]

        # Чтение изображения
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Чтение маски
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Вырезка тайла в нативном масштабе (с дополнением, если окно выходит за край)
        if self.tile_size:
            image = crop_tile_padded(image, y0, x0, self.tile_size, 0)
            mask = crop_tile_padded(mask, y0, x0, self.tile_size, 0)

        # Нормализация маски к 0/1 (float32)
        mask = (mask > 127).astype(np.float32)

        return prepare_sample(image, mask, self.augmentation)
