"""Задача бинарной/многоклассовой сегментации.

Класс ``SegmentationNet`` живёт в подмодуле ``net.py`` и подгружается
лениво: этот модуль лёгкий (без torch/cv2) — его импортируют
``tasks/__init__`` и ``api`` на этапе импорта пакета.

Структура пакета ``tasks/segmentation/``:

- ``net.py`` — ``SegmentationNet`` (бывш. ``LazyNet``): модель + данные + Engine;
- ``augmentations.py`` — подбор пайплайнов аугментаций;
- ``inference.py`` — ``InferenceMixin`` (predict/visualize-делегаты);
- ``onnx.py`` — ``OnnxExportMixin`` (экспорт в ONNX);
- ``optuna.py`` — ``SegmentationOptuna`` (поиск гиперпараметров, extras ``[tune]``).
"""
from __future__ import annotations

from typing import Any

from fast_ml_tools.registry import TASK_REGISTRY
from fast_ml_tools.tasks.base import TaskSpec

__all__ = [
    "SegmentationNet",
    "SegmentationOptuna",
    "LazyNet",
    "LazyNetOptuna",
    "SEGMENTATION_TASK",
    "build_segmentation",
]

# Тяжёлые имена подгружаются лениво (PEP 562): import fast_ml_tools не тянет
# torch/cv2 — базовая установка остаётся лёгкой. optuna (extras ``[tune]``)
# тоже грузится лениво — только при обращении к SegmentationOptuna.
_LAZY_ATTRS = {
    "SegmentationNet": "net",
    "LazyNet": "net",
    "SegmentationOptuna": "optuna",
    "LazyNetOptuna": "optuna",
}


def __getattr__(name: str):
    """Ленивая загрузка SegmentationNet/LazyNet/SegmentationOptuna (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module = importlib.import_module(
            f"fast_ml_tools.tasks.segmentation.{_LAZY_ATTRS[name]}")
        value = getattr(module, name)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'fast_ml_tools.tasks.segmentation' has no attribute '{name}'")


def build_segmentation(model: str | None = None,
                       loss: str | None = None,
                       **kwargs: Any):
    """Создаёт SegmentationNet для сегментации.

    Импорты внутри функции — чтобы модуль задач не тянул torch/smp
    на этапе импорта пакета (задел под ленивые extras).
    """
    import torch.nn as nn

    from fast_ml_tools.tasks.segmentation.net import SegmentationNet

    # ``model`` может быть именем из реестра или готовым nn.Module
    # (docstring fml.train обещает оба варианта)
    if isinstance(model, nn.Module):
        return SegmentationNet(model=model, loss_name=loss, **kwargs)
    return SegmentationNet(model_name=model, loss_name=loss, **kwargs)


SEGMENTATION_TASK = TaskSpec(
    name="segmentation",
    description="Бинарная/многоклассовая сегментация по папкам с изображениями и масками",
    default_model="efficientnetb4_unet",
    default_loss="dice_bce",
    builder=build_segmentation,
    tags=["vision", "dense-prediction"],
)

TASK_REGISTRY.register("segmentation")(SEGMENTATION_TASK)
