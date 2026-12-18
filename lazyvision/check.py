"""
Smoke-проверка установки lazyvision.

Запуск (после pip install lazyvision):
    lazyvision-check            # быстрая проверка
    lazyvision-check --verbose  # с полными трейсбеками ошибок
    python -m lazyvision.check

Логирование: loguru (базовая зависимость пакета).

Что проверяется:
    1.  Импорт пакета, версия
    2.  Публичный API: SegmentationNet, SegmentationOptuna (+ alias'ы)
    3.  Подмодули: preprocessing, visualization, ml.*, logging
    4.  Конструктор SegmentationNet() без аргументов
    5.  Фабрики моделей: тип архитектуры и число входных каналов
        (в т.ч. регрессионная проверка: unetpp* — UnetPlusPlus,
         *_1_channel — 1 канал)
    6.  Функции потерь: создание + вычисление на случайных тензорах
    7.  Метрики сегментации
    8.  Аугментация: применение к тестовой паре image+mask
    9.  Forward-прогон модели на CPU
    10. Функциональная проверка preprocessing.get_mask_bbox

Важно: при первом создании моделей скачиваются ImageNet-веса
efficientnet-b4 (~60 МБ) — нужен интернет или уже заполненный кэш timm.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from loguru import logger


def setup_logging(file_sink: str | Path | None = None) -> None:
    """Настроить логирование: консоль (всегда) + опционально файл."""
    logger.remove()
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    )
    if file_sink is not None:
        Path(file_sink).parent.mkdir(parents=True, exist_ok=True)
        logger.add(file_sink, level="DEBUG", rotation="1 MB", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Импорт пакета
# ---------------------------------------------------------------------------
def _check_import_package() -> str:
    import lazyvision
    assert lazyvision.__version__, "пустая версия"
    return f"version={lazyvision.__version__}"


# ---------------------------------------------------------------------------
# 2. Публичный API
# ---------------------------------------------------------------------------
def _check_public_api() -> None:
    from lazyvision import SegmentationNet, SegmentationOptuna
    assert callable(SegmentationNet) and callable(SegmentationOptuna)


# ---------------------------------------------------------------------------
# 3. Подмодули
# ---------------------------------------------------------------------------
def _check_submodules() -> None:
    from lazyvision import preprocessing, visualization
    from lazyvision.engine import Engine
    from lazyvision.logging import EpochsLogger
    from lazyvision.ml import augmentations, datasets, losses, metrics, models, utils
    from lazyvision.ml.datasets import (
        InferenceDataset,
        MultiDirsDataset,
        create_train_val_datasets_from_multiple_dirs,
        create_weighted_sampler,
    )
    from lazyvision.ml.utils import (
        get_device,
        postprocess_prediction,
        preprocess_image_array_for_model,
    )


# ---------------------------------------------------------------------------
# 4. Конструктор SegmentationNet без аргументов
# ---------------------------------------------------------------------------
def _check_segmentationnet_ctor() -> str:
    from lazyvision import SegmentationNet
    net = SegmentationNet()
    assert net.device is not None
    return f"device={net.device}"


# ---------------------------------------------------------------------------
# 5. Фабрики моделей
# ---------------------------------------------------------------------------
# Ожидаемые (type, in_channels). Регрессионная проверка:
# раньше unetpp* возвращали обычный Unet, а *_1_channel — 3 канала.
EXPECTED_MODELS = {
    "efficientnetb4_unet": ("Unet", 3),
    "efficientnetb4_unet_1_channel": ("Unet", 1),
    "efficientnetb4_unetpp": ("UnetPlusPlus", 3),
    "efficientnetb4_unetpp_1_channel": ("UnetPlusPlus", 1),
}


def _check_model_factories() -> str:
    import lazyvision.ml.models.create_model as cm
    parts = []
    for name, (expected_type, expected_ch) in EXPECTED_MODELS.items():
        model = getattr(cm, name)()
        actual_type = type(model).__name__
        actual_ch = model.encoder._conv_stem.in_channels
        assert actual_type == expected_type, \
            f"{name}: ожидался {expected_type}, получен {actual_type}"
        assert actual_ch == expected_ch, \
            f"{name}: ожидалось {expected_ch} каналов, получено {actual_ch}"
        parts.append(f"{name}={actual_type}/{actual_ch}ch")
    return ", ".join(parts)




# ---------------------------------------------------------------------------
# 6. Функции потерь
# ---------------------------------------------------------------------------
def _check_losses() -> str:
    import torch

    from lazyvision.ml.losses import (
        DiceBCELoss,
        DiceFocalLoss,
        FocalLoss,
        IoUFocalLoss,
        LovaszBCELoss,
    )
    logits = torch.randn(2, 1, 32, 32)
    targets = (torch.rand(2, 1, 32, 32) > 0.5).float()
    for loss_cls in (FocalLoss, DiceBCELoss, DiceFocalLoss, IoUFocalLoss, LovaszBCELoss):
        loss = loss_cls()(logits, targets)
        assert torch.isfinite(loss), f"{loss_cls.__name__} вернул не-конечную потерю"
    return "5/5 finite"


# ---------------------------------------------------------------------------
# 7. Метрики сегментации
# ---------------------------------------------------------------------------
def _check_metrics() -> str:
    import torch

    from lazyvision.ml.metrics import (
        get_segmentation_metrics,
        masks_to_coco_detection,
    )
    metrics = get_segmentation_metrics()
    assert len(metrics) == 3, f"ожидалось 3 метрики, получено {len(metrics)}"
    # mAP-метрики: создание + функциональная проверка на случайных масках
    map_metrics = get_segmentation_metrics(["mAP", "mAP0.5:0.95"])
    assert len(map_metrics) == 2, f"ожидалось 2 mAP метрики, получено {len(map_metrics)}"
    probs = torch.rand(1, 1, 32, 32)
    masks = (torch.rand(1, 1, 32, 32) > 0.8).float()
    preds, targets = masks_to_coco_detection(probs, masks)
    for metric in map_metrics:
        metric.update(preds, targets)
        val = metric.compute()
        assert torch.isfinite(val), f"{metric.__class__.__name__} вернул не-конечное значение"
    return "3 метрики + 2 mAP (map_50, map)"


# ---------------------------------------------------------------------------
# 8. Аугментация
# ---------------------------------------------------------------------------
def _check_augmentations() -> str:
    import numpy as np

    from lazyvision.ml.augmentations import get_imagenet_encoder_augmentation
    aug = get_imagenet_encoder_augmentation(phase="train", size=(64, 64))
    image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    out = aug(image=image, mask=mask)
    assert tuple(out["image"].shape) == (3, 64, 64), f"неверный shape: {out['image'].shape}"
    return "image (3, 64, 64)"


# ---------------------------------------------------------------------------
# 9. Forward-прогон
# ---------------------------------------------------------------------------
def _check_forward() -> str:
    import torch

    from lazyvision.ml.models import efficientnetb4_unet
    model = efficientnetb4_unet()
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert tuple(out.shape) == (1, 1, 64, 64), f"неверный shape: {out.shape}"
    return f"out={tuple(out.shape)}"


# ---------------------------------------------------------------------------
# 10. Препроцессинг
# ---------------------------------------------------------------------------
def _check_bbox() -> str:
    import numpy as np

    from lazyvision.preprocessing import get_mask_bbox
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 1
    bbox = get_mask_bbox(mask)
    assert bbox == (3, 2, 6, 4), f"неверный bbox: {bbox}"
    return f"bbox={bbox}"


# ---------------------------------------------------------------------------
# 11. COCO: JSON-аннотации → бинарные маски
# ---------------------------------------------------------------------------
def _check_coco() -> str:
    import json
    import tempfile

    import cv2
    import numpy as np

    from lazyvision.ml.datasets.coco import coco_to_mask_pairs
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cv2.imwrite(str(root / "im.png"), np.zeros((16, 16, 3), dtype=np.uint8))
        ann = {
            "images": [{"id": 1, "file_name": "im.png", "width": 16, "height": 16}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 7,
                             "segmentation": [[4, 4, 12, 4, 12, 12, 4, 12]]}],
            "categories": [{"id": 7, "name": "obj"}],
        }
        (root / "ann.json").write_text(json.dumps(ann), encoding="utf-8")
        samples, stats = coco_to_mask_pairs(root / "ann.json", image_dir=root,
                                            output_dir=root / "masks")
        assert stats["rendered"] == 1, f"rendered={stats['rendered']}"
        mask = cv2.imread(samples[0][1], cv2.IMREAD_GRAYSCALE)
        assert mask is not None and int((mask > 127).sum()) > 0, "пустая маска"
    return "полигон → маска 16x16"


CHECKS: list[tuple[str, Callable[[], str | None]]] = [
    ("Импорт lazyvision", _check_import_package),
    ("Публичный API: SegmentationNet, SegmentationOptuna (+ alias'ы)", _check_public_api),
    ("Подмодули (preprocessing, visualization, ml.*, logging)", _check_submodules),
    ("SegmentationNet() без аргументов", _check_segmentationnet_ctor),
    ("Фабрики моделей: архитектура и входные каналы", _check_model_factories),
    ("Функции потерь: создание + вычисление", _check_losses),
    ("Метрики сегментации", _check_metrics),
    ("Аугментация: применение к тестовой паре image+mask", _check_augmentations),
    ("Forward-прогон efficientnetb4_unet на CPU", _check_forward),
    ("preprocessing.get_mask_bbox", _check_bbox),
    ("COCO: JSON-аннотации → бинарные маски", _check_coco),
]


def run_checks(verbose: bool = False) -> tuple[int, int]:
    """Выполняет все проверки. Возвращает (passed, total)."""
    results = []
    for name, fn in CHECKS:
        try:
            detail = fn()
            results.append((name, True, detail))
            msg = name + (f" — {detail}" if detail else "")
            logger.success(msg)
        except Exception as e:
            results.append((name, False, str(e)))
            if verbose:
                logger.exception(f"{name} — {e}")
            else:
                logger.error(f"{name} — {e}")
    passed = sum(1 for _, ok, _ in results if ok)
    return passed, len(results)


def main(argv: list[str] | None = None, file_sink: str | Path | None = None) -> int:
    """Точка входа: консольная команда lazyvision-check."""
    parser = argparse.ArgumentParser(
        prog="lazyvision-check",
        description="Smoke-проверка установки lazyvision",
    )
    parser.add_argument("--verbose", action="store_true",
                        help="полные трейсбеки ошибок")
    args = parser.parse_args(argv)

    setup_logging(file_sink=file_sink)
    logger.info("Smoke-тест установки lazyvision")
    passed, total = run_checks(verbose=args.verbose)
    failed = total - passed
    if failed:
        logger.error(f"Итог: {passed}/{total} проверок пройдено, {failed} ошибок")
        return 1
    logger.success(f"Итог: {passed}/{total} проверок пройдено — библиотека установлена корректно")
    return 0


if __name__ == "__main__":
    sys.exit(main())
