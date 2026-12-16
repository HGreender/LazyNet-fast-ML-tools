"""Датасеты сегментации: пары «изображение-маска» из папок и инференс.

Вынесено из ``multi_dirs.py``: конкретные датасеты поверх
:class:`TiledPairsDataset` (ml/datasets/base.py) и лёгкий
:class:`InferenceDataset` для пакетного инференса.
"""
from __future__ import annotations

import os

import cv2
from loguru import logger
from torch.utils.data import Dataset

from fast_ml_tools.ml.datasets.base import TiledPairsDataset
from fast_ml_tools.ml.datasets.pairing import collect_pairs, normalize_mask_suffix

__all__ = [
    "InferenceDataset",
    "MultiDirsDataset",
    "MultiDirsDatasetFromSamples",
]


class MultiDirsDataset(TiledPairsDataset):
    """
    Датасет для работы с несколькими папками изображений и масок.
    Собирает все валидные пары изображение-маска из всех указанных папок.
    Поддерживает несколько суффиксов для масок.
    """

    def __init__(
            self,
            img_dirs: list[str],
            mask_dirs: list[str],
            augmentation=None,
            mask_suffix: str | list[str] = "",
            tile_size: int | None = None,
            tile_stride: int | float | None = None,
            tile_mode: str = "random",
            crops_per_page: int = 1,
            positive_crop_prob: float = 0.5,
            crop_seed: int = 0,
            min_pixels_threshold: int = 10
    ):
        """
        Args:
            img_dirs: Список путей к папкам с изображениями
            mask_dirs: Список путей к папкам с масками (должен быть той же длины, что и img_dirs)
            augmentation: Функция аугментации (опционально)
            mask_suffix: Постфикс для имени файла маски (str или list[str]).
                         Например, "_mask" или ["_mask", "_seg", ""]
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
        self.mask_suffixes = normalize_mask_suffix(mask_suffix)

        # Собираем все валидные пары из всех папок
        samples, _ = collect_pairs(img_dirs, mask_dirs, self.mask_suffixes)

        logger.info(f"MultiDirsDataset: найдено {len(samples)} валидных пар изображение-маска")

        if len(samples) == 0:
            raise ValueError("Не найдено ни одной валидной пары изображение-маска!")

        super().__init__(
            samples=samples,
            augmentation=augmentation,
            tile_size=tile_size,
            tile_stride=tile_stride,
            tile_mode=tile_mode,
            crops_per_page=crops_per_page,
            positive_crop_prob=positive_crop_prob,
            crop_seed=crop_seed,
            min_pixels_threshold=min_pixels_threshold,
        )


class MultiDirsDatasetFromSamples(TiledPairsDataset):
    """
    Датасет, созданный из готового списка пар (img_path, mask_path).
    Используется внутри create_train_val_datasets_from_multiple_dirs.
    """

    def __init__(self, samples: list[tuple[str, str]], augmentation=None,
                 tile_size: int | None = None, tile_stride: int | float | None = None,
                 tile_mode: str = "random",
                 crops_per_page: int = 1,
                 positive_crop_prob: float = 0.5,
                 crop_seed: int = 0,
                 min_pixels_threshold: int = 10):
        """Аргументы — как у :class:`MultiDirsDataset`, но вместо папок
        (img_dirs/mask_dirs/mask_suffix) — готовый список пар ``samples``."""
        super().__init__(
            samples=samples,
            augmentation=augmentation,
            tile_size=tile_size,
            tile_stride=tile_stride,
            tile_mode=tile_mode,
            crops_per_page=crops_per_page,
            positive_crop_prob=positive_crop_prob,
            crop_seed=crop_seed,
            min_pixels_threshold=min_pixels_threshold,
        )


class InferenceDataset(Dataset):
    """
    Легкий датасет для пакетного инференса.
    Читает изображения с диска и возвращает их в формате RGB вместе с метаданными.
    Аугментация применяется отдельно перед подачей в модель.
    """
    def __init__(self, file_paths: list[str]):
        """
        Args:
            file_paths: Список полных путей к изображениям.
        """
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.file_paths[idx]

        # Чтение изображения
        img_cv = cv2.imread(path)

        if img_cv is None:
            # Возвращаем словарь с флагом ошибки, чтобы DataLoader не упал,
            # а мы могли пропустить этот файл в цикле обработки
            return {
                'valid': False,
                'path': path,
                'filename': os.path.basename(path),
                'image_rgb': None,
                'original_size': None
            }

        # Конвертация BGR -> RGB
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        return {
            'valid': True,
            'path': path,
            'filename': os.path.basename(path),
            'image_rgb': img_rgb,
            'original_size': (w, h)  # (Width, Height) для совместимости с cv2.resize
        }
