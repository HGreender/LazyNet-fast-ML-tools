"""ONNX-экспорт для задачи сегментации.

Вынесено из ``net.py``: экспорт модели в ONNX — самостоятельная
возможность, не связанная с тренировочным циклом или инференсом.
Миксин используется ``SegmentationNet`` (требует ``self.model``, ``self.device``,
``self.image_size`` и ``self._resolve()`` из ``FastModel``).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from loguru import logger

from fast_ml_tools.paths import PathArg

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["OnnxExportMixin"]


class OnnxExportMixin:
    """Экспорт модели в ONNX (подмешивается в ``SegmentationNet``)."""

    if TYPE_CHECKING:
        # Контракт миксина: предоставляется классом SegmentationNet (FastModel);
        # объявления — только для type checker'а
        model: torch.nn.Module | None
        device: torch.device
        image_size: tuple[int, ...]

        def _resolve(self, path: PathArg | None) -> Path | None: ...

    def export_to_onnx(
            self,
            onnx_path: PathArg = './fml_data/models/model.onnx',
            input_shape: tuple[int, ...] | None = None,
            opset_version: int = 17,
            dynamic_axes: dict | None = None
    ):
        """
        Экспорт модели в ONNX формат.

        Args:
            onnx_path: Путь для сохранения ONNX модели
            input_shape: Форма входного тензора (batch, channels, height, width).
                По умолчанию выводится из self.image_size: (1, 3, H, W)
            opset_version: Версия ONNX opset
            dynamic_axes: Словарь для динамических осей (опционально)
        """
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Невозможно выполнить экспорт.")

        resolved_path = self._resolve(onnx_path)
        if resolved_path is None:
            raise ValueError("export_to_onnx: путь не задан")

        if input_shape is None:
            # Высоту/ширину берём из image_size, количество каналов по умолчанию 3
            input_shape = (1, 3, self.image_size[0], self.image_size[1])

        # Устанавливаем режим eval
        self.model.eval()

        # Создаем dummy input
        dummy_input = torch.randn(input_shape).to(self.device)

        # Определяем динамические оси (опционально)
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {},
                'output': {}
            }

        # Создаем директорию если нужно
        os.makedirs(os.path.dirname(resolved_path) or '.', exist_ok=True)

        # Экспортируем в ONNX с отключенным Dynamo
        torch.onnx.export(
            self.model,
            (dummy_input,),
            resolved_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            verbose=False,
            dynamo=False
        )

        logger.info(f"Модель успешно экспортирована в ONNX: {onnx_path}")
        return onnx_path
