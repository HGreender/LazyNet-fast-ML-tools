"""Детекторы форматов данных для автоопределения («кинул папку»).

Каждый формат — класс-наследник :class:`FormatDetector`, регистрируемый
декоратором :func:`register_detector` с приоритетом. ``detect_data()``
перебирает детекторы по возрастанию priority и берёт первое совпадение.

Встроенные форматы: ImageFolder, папки imgs/+masks/, маски суффиксом и
COCO (JSON-аннотации + папка изображений). Новые форматы (YOLO-текст,
pose-JSON, датасет с meta.json) добавляются плагином — без правки ядра::

    from lazyvision.data import FormatDetector, register_detector, DataSpec

    @register_detector(priority=50)
    class YoloDetector(FormatDetector):
        def match(self, root):
            if list(root.glob("*.txt")):
                return DataSpec(task="detection", format="yolo",
                                params={"data_dir": root})
            return None
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from lazyvision.data.specs import DataSpec

__all__ = [
    "FormatDetector",
    "register_detector",
    "iter_detectors",
    "IMAGE_EXTS",
    "MASK_DIR_NAMES",
    "IMG_DIR_NAMES",
]

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
MASK_DIR_NAMES = ('masks', 'mask', 'annotations', 'targets')
IMG_DIR_NAMES = ('imgs', 'images', 'img')

_DETECTORS: list[FormatDetector] = []


class FormatDetector:
    """Детектор формата: сопоставляет структуру папки и возвращает ``DataSpec``.

    Наследники задают приоритет через :func:`register_detector` (меньше —
    раньше проверяется) и реализуют ``match(root)``.
    """

    priority: int = 100

    def match(self, root: Path) -> DataSpec | None:
        """``DataSpec``, если формат совпал, иначе ``None``."""
        raise NotImplementedError


def register_detector(priority: int = 100):
    """Декоратор регистрации детектора формата с указанным приоритетом."""
    def decorator(cls):
        detector = cls()
        detector.priority = priority
        _DETECTORS.append(detector)
        _DETECTORS.sort(key=lambda d: d.priority)
        return cls
    return decorator


def iter_detectors() -> list[FormatDetector]:
    """Зарегистрированные детекторы в порядке приоритета."""
    return list(_DETECTORS)


# ------------------------------------------------------------------ утилиты

def images_in(directory: Path) -> list[Path]:
    """Изображения, лежащие непосредственно в ``directory``."""
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def detect_mask_suffix(img_stems: set[str], root: Path) -> str | None:
    """Наиболее частый суффикс масок рядом с изображениями (``img_1_mask`` → ``_mask``)."""
    suffixes = []
    for f in root.iterdir():
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        for stem in img_stems:
            if f.stem.startswith(stem) and f.stem != stem:
                suffixes.append(f.stem[len(stem):])
                break
    if not suffixes:
        return None
    suffix, count = Counter(suffixes).most_common(1)[0]
    # суффикс должен покрывать большинство изображений — иначе это не маски
    if count >= max(1, len(img_stems) // 2):
        return suffix
    return None
# ------------------------------------------------------------------ встроенные детекторы

@register_detector(priority=10)
class MaskDirsDetector(FormatDetector):
    """``root/imgs/`` + ``root/masks/`` (или mask/annotations/targets).

    Проверяется раньше ImageFolder: маски в подпапке тоже изображения и были
    бы ошибочно приняты за второй «класс».
    """

    def match(self, root: Path) -> DataSpec | None:
        subdirs = sorted(p for p in root.iterdir() if p.is_dir())
        img_sub = next((d for d in subdirs if d.name.lower() in IMG_DIR_NAMES), None)
        mask_sub = next((d for d in subdirs if d.name.lower() in MASK_DIR_NAMES), None)
        if img_sub is not None and mask_sub is not None and images_in(img_sub):
            # маски в подпапке могут иметь суффикс (img_1_mask.png) —
            # определяем его, иначе collect_pairs не найдёт ни одной пары
            suffix = detect_mask_suffix({p.stem for p in images_in(img_sub)}, mask_sub) or ""
            return DataSpec(task="segmentation", format="img_mask_dirs",
                            params={"train_img_dirs": [img_sub],
                                    "train_mask_dirs": [mask_sub],
                                    "mask_suffix": suffix})
        return None


@register_detector(priority=15)
class CocoDetector(FormatDetector):
    """COCO JSON (images/annotations/categories) + папка изображений → segmentation.

    Опознаёт экспорты Roboflow/CVAT/аннотационных инструментов:
    ``_annotations.coco.json``, ``annotations.json``, ``instances_default.json``,
    ``*.coco.json``. Изображения — в подпапке images/imgs/img или в корне.
    Приоритет после MaskDirsDetector (10): папки с явными imgs/+masks/ важнее
    случайного JSON; до ImageFolderDetector (20) — иначе ``images/ + valid/``
    от Roboflow опозналась бы как «классификация».
    """

    _KNOWN_JSON_NAMES = ("annotations.json", "instances_default.json",
                         "_annotations.coco.json")

    def match(self, root: Path) -> DataSpec | None:
        ann_file = self._find_ann_file(root)
        if ann_file is None:
            return None
        image_dir = self._find_image_dir(root)
        if image_dir is None:
            return None
        return DataSpec(task="segmentation", format="coco",
                        params={"coco_ann_file": ann_file,
                                "coco_image_dir": image_dir})

    def _find_ann_file(self, root: Path) -> Path | None:
        """COCO JSON в корне: сначала известные имена, затем любые *.json с ключами."""
        for name in self._KNOWN_JSON_NAMES:
            candidate = root / name
            if candidate.is_file() and _is_coco_json(candidate):
                return candidate
        for candidate in sorted(root.glob("*.json")):
            if _is_coco_json(candidate):
                return candidate
        return None

    @staticmethod
    def _find_image_dir(root: Path) -> Path | None:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if d.name.lower() in IMG_DIR_NAMES and images_in(d):
                return d
        return root if images_in(root) else None


def _is_coco_json(path: Path) -> bool:
    """JSON-объект с ключами images и annotations — COCO-разметка."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError, UnicodeDecodeError):
        return False
    return isinstance(data, dict) and "images" in data and "annotations" in data


@register_detector(priority=20)
class ImageFolderDetector(FormatDetector):
    """``root/<class_name>/*.jpg`` — ImageFolder → classification."""

    def match(self, root: Path) -> DataSpec | None:
        subdirs = sorted(p for p in root.iterdir() if p.is_dir())
        class_dirs = [d for d in subdirs if images_in(d)]
        if len(class_dirs) >= 2:
            return DataSpec(task="classification", format="image_folder",
                            params={"train_dir": root})
        return None


@register_detector(priority=30)
class MaskSubdirDetector(FormatDetector):
    """``root/*.jpg`` + ``root/masks/*.png`` — маски в подпапке."""

    def match(self, root: Path) -> DataSpec | None:
        if not images_in(root):
            return None
        mask_sub = next((p for p in root.iterdir()
                         if p.is_dir() and p.name.lower() in MASK_DIR_NAMES), None)
        if mask_sub is not None and images_in(mask_sub):
            # маски в подпапке могут иметь суффикс (img_1_mask.png) —
            # определяем его, иначе collect_pairs не найдёт ни одной пары
            suffix = detect_mask_suffix({p.stem for p in images_in(root)}, mask_sub) or ""
            return DataSpec(task="segmentation", format="img_mask_dir",
                            params={"train_img_dirs": [root],
                                    "train_mask_dirs": [mask_sub],
                                    "mask_suffix": suffix})
        return None


@register_detector(priority=40)
class MaskSuffixDetector(FormatDetector):
    """``root/img.jpg`` + ``root/img_mask.jpg`` — маски суффиксом."""

    def match(self, root: Path) -> DataSpec | None:
        root_imgs = images_in(root)
        if not root_imgs:
            return None
        suffix = detect_mask_suffix({p.stem for p in root_imgs}, root)
        if suffix is not None:
            return DataSpec(task="segmentation", format="img_mask_suffix",
                            params={"train_img_dirs": [root],
                                    "train_mask_dirs": [root],
                                    "mask_suffix": suffix})
        return None
