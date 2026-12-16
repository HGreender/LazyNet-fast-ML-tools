"""Датасет классификации в формате ImageFolder: ``root/<class_name>/*.jpg``.

Вынесено из ``tasks/classification.py``: датасет не зависит от задачи и живёт
рядом с остальными датасетами в ``fast_ml_tools.ml.datasets``. Модуль лёгкий:
cv2 импортируется лениво внутри ``__getitem__``, поэтому импорт пакета
не тянет тяжёлый стек.
"""
from __future__ import annotations

import os

from fast_ml_tools.paths import PathArg

__all__ = ["VALID_EXTENSIONS", "ClassDirsDataset"]

VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


class ClassDirsDataset:
    """Датасет классификации в формате ImageFolder: root/<class_name>/*.jpg.

    Не наследуется от ``torch.utils.data.Dataset`` (маркерный базовый класс
    не нужен: ``DataLoader`` принимает любой объект с ``__len__``/``__getitem__``),
    чтобы модуль не импортировал torch на этапе импорта.
    """

    def __init__(self, root_dir: PathArg, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )
        if not self.classes:
            raise ValueError(f"В {root_dir} не найдено подпапок с классами")

        self.samples: list[tuple[str, int]] = []
        for cls_idx, cls_name in enumerate(self.classes):
            cls_dir = os.path.join(root_dir, cls_name)
            for f in sorted(os.listdir(cls_dir)):
                if f.lower().endswith(VALID_EXTENSIONS):
                    self.samples.append((os.path.join(cls_dir, f), cls_idx))

        if not self.samples:
            raise ValueError(f"В {root_dir} не найдено изображений")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import cv2
        path, label = self.samples[idx]
        img_cv = cv2.imread(path)
        if img_cv is None:
            raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            # albumentations Compose: передаём image= и достаём результат по ключу
            img_rgb = self.transform(image=img_rgb)['image']
        return img_rgb, label
