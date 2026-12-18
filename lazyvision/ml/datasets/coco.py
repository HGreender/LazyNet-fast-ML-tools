"""Формат COCO: JSON-аннотации → пары «изображение-маска» для сегментации.

COCO (``images`` / ``annotations`` / ``categories``) — формат инстанс-
аннотаций, а библиотека решает бинарную сегментацию: аннотации каждого
изображения рендерятся в одну бинарную маску — объединение сегментаций
выбранных категорий. Отрендеренные маски (``<stem>_mask.png``, 0/255)
складываются в отдельную папку, после чего весь существующий пайплайн
(«collect_pairs», стратификация, тайлинг, сэмплеры) работает как обычно.

Поддерживаемые аннотации:

* ``polygon`` — ``segmentation: [[x1, y1, x2, y2, ...], ...]``; внутри
  полигона первый контур — внешний, последующие — «дырки» (зачищаются);
* ``RLE`` — ``segmentation: {"size": [...], "counts": "..."}`` —
  декодируется через ``pycocotools`` (ленивый импорт, только при RLE);
* ``bbox`` без ``segmentation`` — не пригоден для пиксельных масок:
  пропускается со счётчиком в статистике.

Фильтр категорий (``categories``) — список имён или id; ``None`` — все.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from loguru import logger

from lazyvision.ml.datasets.pairing import VALID_EXTENSIONS
from lazyvision.paths import PathArg

__all__ = ["MASK_SUFFIX", "coco_to_mask_pairs", "load_coco_ann"]

#: Именование масок в выходной папке: ``<stem>_mask.png``
MASK_SUFFIX = "_mask"

#: Подпапки с изображениями в экспортах аннотационных инструментов
_IMAGE_SUBDIR_NAMES = ("images", "imgs", "img")


def load_coco_ann(ann_file: PathArg) -> dict[str, Any]:
    """Читает и валидирует COCO JSON (объект с ключами images/annotations).

    Raises:
        FileNotFoundError: файл аннотаций не найден.
        ValueError: файл не является COCO-разметкой.
    """
    path = Path(os.fspath(ann_file))
    if not path.is_file():
        raise FileNotFoundError(f"Файл COCO-аннотаций не найден: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"COCO-аннотации должны быть JSON-объектом: {path}")
    missing = [k for k in ("images", "annotations") if k not in data]
    if missing:
        raise ValueError(
            f"'{path}' не похож на COCO: отсутствуют ключи {missing} "
            "(ожидаются images/annotations/categories)")
    return data


def _allowed_category_ids(categories: list | None,
                          wanted: list[str | int] | None) -> set[int] | None:
    """Множество разрешённых category_id по именам или id; ``None`` — все категории."""
    if wanted is None:
        return None
    if not wanted:
        raise ValueError(
            "coco_categories: пустой список — уберите фильтр (None) или укажите категории")
    id_by_name = {c.get("name"): c.get("id") for c in (categories or []) if isinstance(c, dict)}
    allowed: set[int] = set()
    for item in wanted:
        if isinstance(item, str):
            cid = id_by_name.get(item)
            if cid is None:
                raise ValueError(
                    f"Неизвестная категория COCO '{item}'; "
                    f"доступные имена: {sorted(str(n) for n in id_by_name)}")
            allowed.add(cid)
        else:
            allowed.add(int(item))
    return allowed


def _decode_rle(seg: dict, height: int, width: int) -> np.ndarray | None:
    """RLE-сегментация → бинарная маска (uint8, 0/255) размера изображения."""
    try:
        from pycocotools import mask as mask_utils
    except ImportError as e:
        raise RuntimeError(
            "Для декодирования RLE-аннотаций COCO нужен pycocotools: "
            "pip install pycocotools") from e
    counts = seg.get("counts")
    if counts is None or "size" not in seg:
        return None
    if isinstance(counts, str):
        counts = counts.encode("ascii")
    decoded = np.asarray(mask_utils.decode({"size": seg["size"], "counts": counts}))
    if decoded.ndim == 3:  # список RLE — объединяем
        decoded = decoded.max(axis=0)
    if decoded.shape != (height, width):
        # в экспортах size встречается в обоих порядках — нормализуем
        if decoded.shape == (width, height):
            decoded = decoded.T
        else:
            logger.warning(f"COCO: размер RLE {decoded.shape} не совпадает с изображением "
                           f"({height}, {width}) — аннотация пропущена")
            return None
    return (decoded.astype(np.uint8) > 0).astype(np.uint8) * 255


def _decode_polygon(seg: list, height: int, width: int) -> np.ndarray | None:
    """Полигональная сегментация → бинарная маска (uint8, 0/255).

    Элемент ``seg`` — список полигонов; полигон либо плоский список координат
    ``[x1, y1, x2, y2, ...]``, либо список контуров (внешний + «дырки»).
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    drawn = False
    for poly in seg:
        if not isinstance(poly, (list, tuple)) or len(poly) == 0:
            continue
        rings = list(poly) if isinstance(poly[0], (list, tuple)) else [poly]
        for ring_idx, ring in enumerate(rings):
            pts = np.asarray(ring, dtype=np.float32).reshape(-1, 2)
            if pts.shape[0] < 3:
                continue
            # первый контур — внешний (закрашиваем), остальные — «дырки» (зачищаем)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)],
                         255 if ring_idx == 0 else 0)
            drawn = True
    return mask if drawn else None


def _decode_segmentation(seg: Any, height: int, width: int) -> np.ndarray | None:
    """``segmentation`` аннотации → бинарная маска; ``None`` — пиксельной сегментации нет."""
    if isinstance(seg, dict):
        return _decode_rle(seg, height, width)
    if isinstance(seg, list) and seg:
        return _decode_polygon(seg, height, width)
    return None


def _resolve_image_path(file_name: str, search_dirs: list[Path]) -> Path | None:
    """Ищет файл изображения по ``file_name`` из COCO в папках поиска.

    Сначала точный относительный путь, затем совпадение по stem'у с
    перебором стандартных расширений (в экспортах расширение иногда
    расходится с указанным в JSON).
    """
    rel = Path(file_name)
    if rel.is_absolute():
        return rel if rel.is_file() else None
    for d in search_dirs:
        candidate = d / rel
        if candidate.is_file():
            return candidate
    for d in search_dirs:
        for ext in VALID_EXTENSIONS:
            candidate = d / f"{rel.stem}{ext}"
            if candidate.is_file():
                return candidate
    return None


def coco_to_mask_pairs(ann_file: PathArg,
                       image_dir: PathArg | None = None,
                       output_dir: PathArg | None = None,
                       categories: list[str | int] | None = None,
                       ) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    """Конвертирует COCO JSON в пары (путь_к_изображению, путь_к_маске).

    Каждому изображению рендерится одна бинарная маска — объединение
    сегментаций всех аннотаций выбранных категорий (формат инстанс-разметки
    сворачивается в бинарную сегментацию). Маски сохраняются как
    ``<stem>_mask.png`` (0/255).

    Args:
        ann_file: путь к COCO JSON (images/annotations/categories).
        image_dir: папка с изображениями. По умолчанию — подпапки
            images/imgs/img рядом с аннотациями, затем папка самих аннотаций.
        output_dir: папка для отрендеренных масок.
            По умолчанию — ``<папка_аннотаций>/coco_masks``.
        categories: какие категории включать в маски — имена или id.
            ``None`` — все категории.

    Returns:
        (samples, stats): список пар (img_path, mask_path) и статистика
        рендеринга (счётчики, ``image_dirs``, ``masks_dir``).

    Raises:
        FileNotFoundError: файл аннотаций не найден.
        ValueError: файл не COCO, неизвестная категория или ни одной
            изображения с пиксельными аннотациями.
    """
    data = load_coco_ann(ann_file)
    ann_path = Path(os.fspath(ann_file))
    allowed = _allowed_category_ids(data.get("categories"), categories)

    # Папки поиска изображений: явная image_dir → подпапки рядом с аннотациями
    if image_dir is not None:
        search_dirs = [Path(os.fspath(image_dir))]
    else:
        search_dirs = [ann_path.parent / name for name in _IMAGE_SUBDIR_NAMES]
        search_dirs = [d for d in search_dirs if d.is_dir()]
        search_dirs.append(ann_path.parent)

    masks_dir = (Path(os.fspath(output_dir)) if output_dir is not None
                 else ann_path.parent / "coco_masks")
    masks_dir.mkdir(parents=True, exist_ok=True)

    images_by_id: dict[Any, dict] = {img.get("id"): img
                                     for img in data["images"] if isinstance(img, dict)}

    # Группируем подходящие аннотации по изображениям
    anns_by_image: dict[Any, list[dict]] = defaultdict(list)
    bbox_only = 0
    for ann in data["annotations"]:
        if not isinstance(ann, dict):
            continue
        if allowed is not None and ann.get("category_id") not in allowed:
            continue
        seg = ann.get("segmentation")
        if seg is None or seg == [] or seg == {}:
            # bbox без пиксельной сегментации — не годится для маски
            bbox_only += 1
            continue
        anns_by_image[ann.get("image_id")].append(ann)

    samples: list[tuple[str, str]] = []
    missing_images = 0
    missing_meta = 0
    image_dirs: list[str] = []  # уникальные, в порядке появления
    for img_id, anns in anns_by_image.items():
        img_meta = images_by_id.get(img_id)
        if img_meta is None or not img_meta.get("file_name"):
            missing_meta += 1
            continue
        file_name = img_meta["file_name"]
        img_path = _resolve_image_path(file_name, search_dirs)
        image = cv2.imread(str(img_path)) if img_path is not None else None
        if image is None or img_path is None:
            logger.warning(f"COCO: изображение не найдено или не читается "
                           f"'{file_name}' (id={img_id}) — пропущено")
            missing_images += 1
            continue
        height, width = image.shape[:2]

        combined = np.zeros((height, width), dtype=np.uint8)
        for ann in anns:
            decoded = _decode_segmentation(ann.get("segmentation"), height, width)
            if decoded is not None:
                combined = np.maximum(combined, decoded)

        stem = Path(file_name).stem
        mask_path = masks_dir / f"{stem}{MASK_SUFFIX}.png"
        if not cv2.imwrite(str(mask_path), combined):
            logger.warning(f"COCO: не удалось записать маску {mask_path} — пропущено")
            continue
        parent = str(img_path.parent)
        if parent not in image_dirs:
            image_dirs.append(parent)
        samples.append((str(img_path), str(mask_path)))

    stats: dict[str, Any] = {
        "images": len(data["images"]),
        "annotations": len(data["annotations"]),
        "rendered": len(samples),
        "bbox_only_skipped": bbox_only,
        "missing_images": missing_images,
        "missing_image_meta": missing_meta,
        "categories": "all" if allowed is None else sorted(allowed),
        "image_dirs": image_dirs,
        "masks_dir": str(masks_dir),
    }
    logger.info(
        f"COCO: отрендерено {len(samples)} масок → {masks_dir} "
        f"(аннотаций: {stats['annotations']}, bbox-без-сегментации пропущено: {bbox_only}, "
        f"изображений не найдено: {missing_images})")

    if not samples:
        raise ValueError(
            f"COCO '{ann_path}': ни одного изображения с пиксельными аннотациями — "
            "проверьте coco_categories (категории) и пути к изображениям")
    return samples, stats
