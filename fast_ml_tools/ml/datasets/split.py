"""Train/val-сплит датасетов сегментации из нескольких папок.

Вынесено из ``multi_dirs.py``: сбор пар (ml/datasets/pairing.py),
стратификация по наличию объектов в маске и построение
:class:`MultiDirsDatasetFromSamples` для train и val.
"""
from __future__ import annotations

import random

import cv2
import numpy as np
from loguru import logger

from fast_ml_tools.ml.datasets.datasets import MultiDirsDatasetFromSamples
from fast_ml_tools.ml.datasets.pairing import collect_pairs, normalize_mask_suffix

__all__ = ["create_train_val_datasets_from_multiple_dirs"]


def create_train_val_datasets_from_multiple_dirs(
        img_dirs: list[str],
        mask_dirs: list[str],
        train_ratio: float = 0.8,
        seed: int = 42,
        train_augmentation=None,
        val_augmentation=None,
        mask_suffix: str | list[str] = "",
        stratify_by_mask: bool = False,
        min_pixels_threshold: int = 10,
        tile_size: int | None = None,
        tile_stride: int | float | None = None,
        tile_mode: str = "random",
        crops_per_page: int = 1,
        positive_crop_prob: float = 0.5,
        crop_seed: int | None = None
) -> tuple[MultiDirsDatasetFromSamples, MultiDirsDatasetFromSamples]:
    """
    Создаёт тренировочный и валидационный датасеты из нескольких папок с изображениями и масками.
    Поддерживает стратификацию по наличию объектов в маске.

    Args:
        img_dirs: Список путей к папкам с оригинальными изображениями
        mask_dirs: Список путей к папкам с масками
        train_ratio: Доля данных для тренировки (по умолчанию 0.8)
        seed: Seed для воспроизводимости разбиения
        train_augmentation: Функция аугментации для train-датасета
        val_augmentation: Функция аугментации для val-датасета
        mask_suffix: Постфикс для имени файла маски (str или list[str]).
                     Например, "_mask" или ["_mask", "_seg", ""]
        stratify_by_mask: Если True, выполняет стратификацию по наличию объектов в маске
        min_pixels_threshold: Минимальное количество пикселей в маске для считания сэмпла positive
        tile_mode: 'random' - случайные кропы на эпоху (по умолчанию), 'grid' - сетка тайлов.
        crops_per_page: Число кропов на страницу в режиме 'random'.
        positive_crop_prob: Вероятность того, что центр кропа берётся из GT-бабла.
        crop_seed: Seed генерации кропов; по умолчанию seed.

    Returns:
        Кортеж (train_dataset, val_dataset)
    """
    # Нормализуем суффиксы и собираем все валидные пары из всех папок
    mask_suffixes = normalize_mask_suffix(mask_suffix)
    all_samples, missing_count = collect_pairs(img_dirs, mask_dirs, mask_suffixes)

    logger.info(f"Found {len(all_samples)} valid pairs across all directories. "
                f"Skipped {missing_count} images due to missing masks.")

    if len(all_samples) == 0:
        raise ValueError("No valid image-mask pairs found! Check paths and file extensions.")

    # Стратификация по маскам (если включена)
    if stratify_by_mask:
        logger.info(f"Выполняется стратификация с порогом {min_pixels_threshold} пикселей...")

        # Разделяем сэмплы на positive и negative
        positive_samples = []
        negative_samples = []

        for img_path, mask_path in all_samples:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                num_pixels = np.sum(mask > 127)
                if num_pixels >= min_pixels_threshold:
                    positive_samples.append((img_path, mask_path))
                else:
                    negative_samples.append((img_path, mask_path))

        logger.info(f"Positive samples (>= {min_pixels_threshold} pixels): {len(positive_samples)}")
        logger.info(f"Negative samples (< {min_pixels_threshold} pixels): {len(negative_samples)}")

        # Перемешиваем отдельно positive и negative
        random.seed(seed)
        random.shuffle(positive_samples)
        random.shuffle(negative_samples)

        # Рассчитываем split для каждого класса
        pos_split_idx = int(len(positive_samples) * train_ratio)
        neg_split_idx = int(len(negative_samples) * train_ratio)

        train_positive = positive_samples[:pos_split_idx]
        val_positive = positive_samples[pos_split_idx:]

        train_negative = negative_samples[:neg_split_idx]
        val_negative = negative_samples[neg_split_idx:]

        # Объединяем и перемешиваем
        train_samples = train_positive + train_negative
        val_samples = val_positive + val_negative

        random.shuffle(train_samples)
        random.shuffle(val_samples)

        logger.info("После стратификации:")
        logger.info(f"  Train: {len(train_samples)} (positive: {len(train_positive)}, "
                    f"negative: {len(train_negative)})")
        logger.info(f"  Val: {len(val_samples)} (positive: {len(val_positive)}, "
                    f"negative: {len(val_negative)})")
    else:
        # Обычный случайный split без стратификации
        random.seed(seed)
        random.shuffle(all_samples)

        split_idx = int(len(all_samples) * train_ratio)
        train_samples = all_samples[:split_idx]
        val_samples = all_samples[split_idx:]

        logger.info(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")

    train_dataset = MultiDirsDatasetFromSamples(
        samples=train_samples,
        augmentation=train_augmentation,
        tile_size=tile_size,
        tile_stride=tile_stride,
        tile_mode=tile_mode,
        crops_per_page=crops_per_page,
        positive_crop_prob=positive_crop_prob,
        crop_seed=seed if crop_seed is None else crop_seed,
        min_pixels_threshold=min_pixels_threshold
    )

    val_dataset = MultiDirsDatasetFromSamples(
        samples=val_samples,
        augmentation=val_augmentation,
        tile_size=tile_size,
        tile_stride=tile_stride,
        tile_mode=tile_mode,
        crops_per_page=crops_per_page,
        positive_crop_prob=positive_crop_prob,
        crop_seed=seed if crop_seed is None else crop_seed,
        min_pixels_threshold=min_pixels_threshold
    )

    return train_dataset, val_dataset
