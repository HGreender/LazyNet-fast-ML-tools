"""Сбор пар «изображение-маска» из нескольких папок.

Вынесено из ``multi_dirs.py``: нормализация суффиксов масок, поиск файла
маски и сбор валидных пар — логика, ранее дублировавшаяся в
``MultiDirsDataset`` и ``create_train_val_datasets_from_multiple_dirs``.
"""
from __future__ import annotations

import os

from loguru import logger

__all__ = [
    "VALID_EXTENSIONS",
    "collect_pairs",
    "find_mask_file",
    "normalize_mask_suffix",
]

#: Поддерживаемые расширения изображений
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')


def normalize_mask_suffix(mask_suffix):
    """Нормализует mask_suffix к списку строк."""
    if isinstance(mask_suffix, str):
        return [mask_suffix] if mask_suffix else [""]
    elif isinstance(mask_suffix, (list, tuple)):
        return list(mask_suffix) if mask_suffix else [""]
    else:
        raise ValueError(f"mask_suffix должен быть str или list[str], получен {type(mask_suffix)}")


def find_mask_file(mask_dir: str, base_name: str, mask_suffixes: list[str]) -> str | None:
    """
    Ищет файл маски в директории по базовому имени и списку суффиксов.
    Возвращает путь к первой найденной маске или None.

    Расширение перебирается: ``.png`` — первым (историческое поведение),
    затем остальные из ``VALID_EXTENSIONS`` (маски .jpg/.bmp/.tif тоже
    валидны — cv2.imread читает их наравне с png).
    """
    exts = (".png", *(e for e in VALID_EXTENSIONS if e != ".png"))
    for suffix in mask_suffixes:
        for ext in exts:
            mask_name = f"{base_name}{suffix}{ext}"
            mask_path = os.path.join(mask_dir, mask_name)
            if os.path.exists(mask_path):
                return mask_path
    return None


def collect_pairs(img_dirs: list[str], mask_dirs: list[str],
                  mask_suffixes: list[str]) -> tuple[list[tuple[str, str]], int]:
    """
    Собирает все валидные пары (img_path, mask_path) из всех указанных папок.

    Несуществующие папки пропускаются с предупреждением; изображения без
    подходящей маски считаются пропущенными.

    Returns:
        (samples, missing_count): список пар и число изображений без маски.
    """
    if len(img_dirs) != len(mask_dirs):
        raise ValueError(f"Количество папок с изображениями ({len(img_dirs)}) "
                         f"не совпадает с количеством папок с масками ({len(mask_dirs)})")

    samples = []
    missing_count = 0

    for img_dir, mask_dir in zip(img_dirs, mask_dirs, strict=False):
        if not os.path.exists(img_dir):
            logger.warning(f"Папка {img_dir} не существует, пропускаем")
            continue
        if not os.path.exists(mask_dir):
            logger.warning(f"Папка {mask_dir} не существует, пропускаем")
            continue

        # Получаем список всех изображений в текущей папке
        all_imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(VALID_EXTENSIONS)]

        for img_name in all_imgs:
            name_without_ext = os.path.splitext(img_name)[0]
            # Ищем маску с любым из указанных суффиксов
            mask_path = find_mask_file(mask_dir, name_without_ext, mask_suffixes)

            if mask_path:
                img_path = os.path.join(img_dir, img_name)
                samples.append((img_path, mask_path))
            else:
                missing_count += 1

    return samples, missing_count
