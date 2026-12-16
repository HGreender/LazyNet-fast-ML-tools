"""Сэмплеры балансировки классов для датасетов сегментации.

Вынесено из ``multi_dirs.py``: взвешенная выборка сэмплов по наличию
positive-пикселей в маске (WeightedRandomSampler для целых изображений/
тайлов и поз-aware сэмплер для random-crop датасетов).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from loguru import logger
from torch.utils.data import Sampler, WeightedRandomSampler

__all__ = ["CropWeightedSampler", "create_weighted_sampler"]


class CropWeightedSampler(Sampler):
    """
    Сэмплер для random-crop датасетов: веса читаются из датасета в начале каждой
    эпохи (после set_epoch), поэтому остаются синхронными с перегенерированными кропами.
    """

    def __init__(self, dataset, positive_weight: float = 5.0):
        self.dataset = dataset
        self.positive_weight = positive_weight

    def __iter__(self):
        weights = torch.tensor([self.positive_weight if p else 1.0
                                for p in self.dataset.crop_positive], dtype=torch.float32)
        idx = torch.multinomial(weights, num_samples=len(self.dataset), replacement=True)
        return iter(idx.tolist())

    def __len__(self):
        return len(self.dataset)


def create_weighted_sampler(dataset,
                            min_pixels_threshold: int = 10,
                            positive_weight: float = 5.0) -> WeightedRandomSampler:
    """
    Создаёт WeightedRandomSampler для балансировки классов.

    Args:
        dataset: Датасет с сэмплами
        min_pixels_threshold: Порог для определения positive-класса
        positive_weight: Вес для positive-классов (negative получает вес 1.0)

    Returns:
        WeightedRandomSampler (или CropWeightedSampler для random-crop режима)
    """
    if getattr(dataset, 'tile_mode', None) == 'random':
        logger.info(f"WeightedSampler: random-crop mode, positive_weight={positive_weight}")
        return CropWeightedSampler(dataset, positive_weight=positive_weight)

    weights = []
    positive_count = 0
    negative_count = 0

    tile_counts = getattr(dataset, 'tile_counts', None)
    for pair_idx, (_img_path, mask_path) in enumerate(dataset.samples):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            num_pixels = np.sum(mask > 127)
            # Для тайловых датасетов вес пары повторяется по числу её тайлов,
            # чтобы длина weights совпадала с len(dataset)
            count = tile_counts[pair_idx] if tile_counts is not None else 1
            if num_pixels >= min_pixels_threshold:
                weights.extend([positive_weight] * count)
                positive_count += 1
            else:
                weights.extend([1.0] * count)
                negative_count += 1

    logger.info(f"WeightedSampler: positive={positive_count}, negative={negative_count}, "
                f"weight ratio={positive_weight}:1")

    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return sampler
