"""Автоопределение формата данных и задачи по структуре папки.

Принцип «кинул папку»: ``fml.train("data/")`` — библиотека сама смотрит
на структуру папки и определяет задачу и параметры данных. Логика
распознавания живёт в детекторах форматов (:mod:`fast_ml_tools.data.detectors`);
этот модуль — только оркестрация: :func:`detect_data` перебирает
зарегистрированные детекторы по приоритету и берёт первое совпадение.

Встроенные форматы:

* ``root/<class_name>/*.jpg``            → classification (ImageFolder);
* ``root/imgs/ + root/masks/``           → segmentation (пары по имени);
* ``root/*.jpg + root/masks/*.png``      → segmentation (маски в подпапке);
* ``root/*.jpg + root/*_mask.jpg``       → segmentation (суффикс масок).

Явные аргументы ``fml.train(train_img_dirs=..., ...)`` переопределяют
автоопределение; не удалось определить — понятная ошибка со списком
поддерживаемых форматов. Новые форматы добавляются через
:func:`~fast_ml_tools.data.detectors.register_detector` (в т.ч. из плагинов).
"""
from __future__ import annotations

from fast_ml_tools.data.detectors import (IMAGE_EXTS,
                                          FormatDetector,
                                          iter_detectors,
                                          register_detector)
from fast_ml_tools.data.specs import DataSpec
from fast_ml_tools.paths import PathArg, resolve_path

__all__ = ["detect_data", "IMAGE_EXTS", "FormatDetector", "register_detector"]


def detect_data(root: PathArg, base_dir: PathArg = None) -> DataSpec:
    """Определяет задачу и параметры данных по структуре папки ``root``.

    Returns:
        ``DataSpec`` с полями ``task``, ``format``, ``params``.

    Raises:
        FileNotFoundError: папка не существует.
        ValueError: формат не опознан (с подсказкой поддерживаемых форматов).
    """
    root = resolve_path(root, base_dir)
    if root is None or not root.is_dir():
        raise FileNotFoundError(f"Папка с данными не найдена: {root}")

    for detector in iter_detectors():
        spec = detector.match(root)
        if spec is not None:
            return spec

    raise ValueError(
        f"Не удалось определить формат данных в '{root}'. Поддерживаются:\n"
        f"  1) ImageFolder:      root/<class_name>/*.jpg  → classification\n"
        f"  2) Папки imgs/+masks/: root/imgs/ + root/masks/ → segmentation\n"
        f"  3) Суффикс масок:    root/img.jpg + root/img_mask.jpg → segmentation\n"
        f"Укажите задачу и папки явно: fml.train(task=..., train_img_dirs=..., "
        f"train_mask_dirs=...)"
    )