"""Задача бинарной/многоклассовой сегментации.

Тонкая обёртка над ``SegmentationNet``: показывает, как задача
выражается через TaskSpec, не требуя изменения кода задачи.
"""
from __future__ import annotations

from typing import Any

from fast_ml_tools.registry import TASK_REGISTRY
from fast_ml_tools.tasks.base import TaskSpec


def build_segmentation(model: str | None = None,
                       loss: str | None = None,
                       **kwargs: Any):
    """Создаёт SegmentationNet для сегментации.

    Импорты внутри функции — чтобы модуль задач не тянул torch/smp
    на этапе импорта пакета (задел под ленивые extras).
    """
    import torch.nn as nn

    from fast_ml_tools.lazy.lazy import SegmentationNet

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
