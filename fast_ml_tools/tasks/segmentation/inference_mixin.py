"""Совместимый API инференса сегментации (делегирование ``SegmentationPredictor``).

Вынесено из ``net.py``: вся инференс-обвязка ``SegmentationNet`` — ленивый
предиктор и тонкие обёртки над ``SegmentationPredictor`` с сохранёнными
историческими сигнатурами (``predict_single``/``predict_folder``/
``_predict_mask``/визуализации). Миксин требует ``self.model``,
``self.device``, настроек тайлинга и ``self._resolve()`` из ``FastModel``.

Имя модуля — ``inference_mixin.py`` (а не ``inference.py``), чтобы избежать
коллизии с ядровым модулем ``fast_ml_tools/inference.py``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fast_ml_tools.paths import PathArg

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["InferenceMixin"]


class InferenceMixin:
    """Инференс-методы задачи сегментации (подмешиваются в ``SegmentationNet``)."""

    if TYPE_CHECKING:
        # Контракт миксина: предоставляется классом-владельцем SegmentationNet
        # (метод FastModel._resolve); объявления — только для type checker'а
        def _resolve(self, path: PathArg | None) -> Path | None: ...

    @property
    def predictor(self):
        """Ленивый предиктор сегментации на основе текущей модели и настроек тайлинга."""
        from fast_ml_tools.inference import SegmentationPredictor
        if self._predictor is None:
            self._predictor = SegmentationPredictor(
                model=self.model,
                device=self.device,
                val_augmentation=self.val_augmentation,
                tile_size=self.tile_size,
                tile_stride=self.tile_stride,
                tile_pad_value=self.tile_pad_value,
                tile_stitch_mode=self.tile_stitch_mode,
                tiled_mean=self._tiled_mean,
                tiled_std=self._tiled_std,
            )
        return self._predictor

    def _predict_mask(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            return_probabilities: bool = False,
            class_idx: int = 0,
            use_tiling: bool | None = None
    ):
        """(совместимость) → SegmentationPredictor.predict_array.

        Returns:
            tuple: (binary_mask, prob_map_resized | None, original_size)
        """
        return self.predictor.predict_array(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=return_probabilities,
            class_idx=class_idx,
            use_tiling=use_tiling,
        )

    def predict_single(
            self,
            image_path: PathArg,
            threshold: float = 0.5,
            visualize: bool = True,
            save_concat_path: PathArg | None = None,
            save_mask_path: PathArg | None = None,
            save_overlay_path: PathArg | None = None,
            overlay_color: tuple[int, ...] = (0, 255, 0),
            overlay_strength: float = 0.5,
            use_tiling: bool | None = None,
            return_probabilities: bool = False
    ):
        """Предсказание для одного изображения (делегирование предиктору)."""
        return self.predictor.predict_path(
            image_path=self._resolve(image_path),
            threshold=threshold,
            visualize=visualize,
            save_concat_path=self._resolve(save_concat_path),
            save_mask_path=self._resolve(save_mask_path),
            save_overlay_path=self._resolve(save_overlay_path),
            overlay_color=overlay_color,
            overlay_strength=overlay_strength,
            use_tiling=use_tiling,
            return_probabilities=return_probabilities,
        )
    def predict_image(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            use_tiling: bool | None = None,
            return_probabilities: bool = False
    ):
        """Предсказание для numpy array изображения (делегирование предиктору)."""
        binary_mask, prob_map, _ = self.predictor.predict_array(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=True,
            use_tiling=use_tiling,
        )
        if return_probabilities:
            return binary_mask, prob_map
        return binary_mask

    def predict_folder(
            self,
            input_dir: PathArg,
            output_dir: PathArg = './fml_data/predictions/',
            threshold: float = 0.5,
            save_masks: bool = True,
            save_concat: bool = True,
            save_overlay: bool = True,
            batch_size: int = 50,
            num_workers: int = 2,
            save_workers: int = 4,
            mask_suffix: str = '_mask',
            viz_suffix: str = '_viz',
            overlay_suffix: str = '_overlay',
            overlay_color: tuple[int, ...] = (0, 255, 0),
            overlay_strength: float = 0.5,
            use_tiling: bool | None = None,
    ):
        """Пакетный инференс папки (делегирование предиктору)."""
        return self.predictor.predict_folder(
            input_dir=self._resolve(input_dir),
            output_dir=self._resolve(output_dir),
            threshold=threshold,
            save_masks=save_masks,
            save_concat=save_concat,
            save_overlay=save_overlay,
            batch_size=batch_size,
            num_workers=num_workers,
            save_workers=save_workers,
            mask_suffix=mask_suffix,
            viz_suffix=viz_suffix,
            overlay_suffix=overlay_suffix,
            overlay_color=overlay_color,
            overlay_strength=overlay_strength,
            use_tiling=use_tiling,
        )

    def visualize_heatmap_contours(
            self,
            image_path: PathArg,
            min_threshold: float = 1e-5,
            save_path: PathArg | None = None,
            is_show: bool = True,
            class_idx: int = 0
    ):
        """Визуализация контуров и диапазонов активации (делегирование предиктору)."""
        return self.predictor.visualize_path(
            image_path=self._resolve(image_path),
            min_threshold=min_threshold,
            save_path=self._resolve(save_path),
            is_show=is_show,
            class_idx=class_idx,
        )

    def visualize_folder_heatmaps(
            self,
            input_dir: PathArg,
            output_dir: PathArg = './fml_data/heatmap_viz/',
            min_threshold: float = 1e-5,
            class_idx: int = 0,
            save_contours_only: bool = False
    ):
        """Пакетная визуализация тепловых карт (делегирование предиктору).

        save_contours_only — исторический параметр, больше не используется.
        """
        return self.predictor.visualize_folder(
            input_dir=self._resolve(input_dir),
            output_dir=self._resolve(output_dir),
            min_threshold=min_threshold,
            class_idx=class_idx,
        )
