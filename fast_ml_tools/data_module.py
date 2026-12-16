"""Модули данных: построение датасетов и лоадеров для каждой задачи.

Единый контракт (базовый класс :class:`DataModule`): ``train_loader`` /
``val_loader`` (+ предметные ``train_dataset`` / ``val_dataset`` / ``classes``).
Обёртки задач (``SegmentationNet``, ``ClassificationNet``) делегируют данные модулю и
собирают только модель/оптимизатор/Engine — это убирает дублирование между
конструкторами сегментации и классификации и делает загрузку данных
автономно тестируемой.

Тяжёлые импорты (torch, датасеты, аугментации) — ленивые, внутри конструкторов,
поэтому модуль лёгкий на импорте.
"""
from __future__ import annotations

import logging
import os
from typing import Any

__all__ = ["DataModule", "SegmentationDataModule", "ClassificationDataModule"]

logger = logging.getLogger(__name__)


class DataModule:
    """Базовый класс модуля данных.

    Наследники строят датасеты и лоадеры в конструкторе и выставляют их
    атрибутами: ``train_loader``, ``val_loader`` и при необходимости
    ``train_dataset``, ``val_dataset``, ``classes``. Если данных нет
    (режим инференса без обучения) — лоадеры остаются ``None``.
    """

    train_loader: Any = None
    val_loader: Any = None


class SegmentationDataModule(DataModule):
    """Данные сегментации: папки пар «изображение/маска».

    Обрабатывает train/val-сплит (или явные val-папки), взвешенный сэмплер
    при дисбалансе классов и тайлинг. Параметры зеркалят конструктор
    ``SegmentationNet`` — логика сборки вынесена из него целиком.
    """

    def __init__(self, *,
                 train_img_dirs, train_mask_dirs,
                 val_img_dirs, val_mask_dirs,
                 mask_suffix, train_ratio, seed,
                 train_augmentation, val_augmentation,
                 tile_size, tile_stride, tile_mode,
                 crops_per_page, positive_crop_prob,
                 stratify_by_mask, min_pixels_threshold, positive_weight,
                 batch_size, num_workers):
        from torch.utils.data import DataLoader

        from fast_ml_tools.ml.datasets import (
            MultiDirsDataset,
            create_train_val_datasets_from_multiple_dirs,
            create_weighted_sampler,
        )

        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None

        if not (train_img_dirs and train_mask_dirs):
            return  # данных нет — режим инференса, лоадеры остаются None

        if len(train_img_dirs) != len(train_mask_dirs):
            raise ValueError("Количество папок с изображениями и масками для обучения должно совпадать.")

        if val_img_dirs is None or val_mask_dirs is None:
            # нет явной валидации — сплитим train на train/val
            self.train_dataset, self.val_dataset = create_train_val_datasets_from_multiple_dirs(
                img_dirs=train_img_dirs,
                mask_dirs=train_mask_dirs,
                train_ratio=train_ratio,
                seed=seed,
                train_augmentation=train_augmentation,
                val_augmentation=val_augmentation,
                mask_suffix=mask_suffix,
                stratify_by_mask=stratify_by_mask,
                min_pixels_threshold=min_pixels_threshold,
                tile_size=tile_size,
                tile_stride=tile_stride,
                tile_mode=tile_mode,
                crops_per_page=crops_per_page,
                positive_crop_prob=positive_crop_prob,
            )
        else:
            if len(val_img_dirs) != len(val_mask_dirs):
                raise ValueError("Количество папок с изображениями и масками для валидации должно совпадать.")
            self.train_dataset = MultiDirsDataset(
                img_dirs=train_img_dirs,
                mask_dirs=train_mask_dirs,
                augmentation=train_augmentation,
                mask_suffix=mask_suffix,
                tile_size=tile_size,
                tile_stride=tile_stride,
                tile_mode=tile_mode,
                crops_per_page=crops_per_page,
                positive_crop_prob=positive_crop_prob,
            )
            self.val_dataset = MultiDirsDataset(
                img_dirs=val_img_dirs,
                mask_dirs=val_mask_dirs,
                augmentation=val_augmentation,
                mask_suffix=mask_suffix,
                tile_size=tile_size,
                tile_stride=tile_stride,
                tile_mode=tile_mode,
                crops_per_page=crops_per_page,
                positive_crop_prob=positive_crop_prob,
            )

        if self.train_dataset:
            # взвешенный сэмплер (баланс классов) применим только когда train и val
            # одного типа датасета и несут информацию о весах (атрибут samples)
            if (isinstance(self.train_dataset, type(self.val_dataset))
                    and hasattr(self.train_dataset, 'samples')):
                sampler = create_weighted_sampler(
                    self.train_dataset,
                    min_pixels_threshold=min_pixels_threshold,
                    positive_weight=positive_weight,
                )
                self.train_loader = DataLoader(
                    self.train_dataset,
                    batch_size=batch_size,
                    sampler=sampler,  # сэмплер вместо shuffle
                    num_workers=num_workers,
                    pin_memory=True,
                )
            else:
                self.train_loader = DataLoader(
                    self.train_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=True,
                )

        if self.val_dataset:
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )
class ClassificationDataModule(DataModule):
    """Данные классификации: ImageFolder-подобные папки (train/val).

    ``classes`` (отсортированный список имён классов) определяется по train-
    датасету. Без отдельной val-папки валидация идёт по train (упрощённый режим).
    """

    def __init__(self, *, train_dir, val_dir, image_size, batch_size, num_workers):
        from torch.utils.data import DataLoader

        # Датасет и аугментации — из fast_ml_tools.ml (зависимость от tasks разорвана)
        from fast_ml_tools.ml.augmentations import get_classification_augmentation
        from fast_ml_tools.ml.datasets import ClassDirsDataset

        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None
        self.classes = None

        if not train_dir:
            return

        train_tf = get_classification_augmentation('train', image_size)
        val_tf = get_classification_augmentation('valid', image_size)
        train_ds = ClassDirsDataset(train_dir, transform=train_tf)
        self.train_dataset = train_ds
        self.classes = train_ds.classes

        if val_dir and os.path.isdir(val_dir):
            val_ds = ClassDirsDataset(val_dir, transform=val_tf)
            self.val_dataset = val_ds
            self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=True)
        else:
            # без отдельной валидации — валидируемся на train (упрощённый режим)
            logger.warning(
                "Предупреждение: val_dir не задан — валидация идёт по train-данным; "
                "переобучение в этом режиме не детектируется. "
                "Задайте val_dir для честной early-stopping-оценки.")
            self.val_dataset = train_ds
            self.val_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=True)
        self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                       num_workers=num_workers, pin_memory=True)
