"""Сериализуемые описания форматов данных и автоопределение задачи.

``DataSpec`` — результат работы :func:`fast_ml_tools.data.autodetect.detect_data`:
какая задача выведена из структуры папки и какие параметры фасада
``fml.train()`` она подставляет автоматически.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["DataSpec"]


@dataclass
class DataSpec:
    """Формат данных и задача, выведенные из структуры папки.

    Attributes:
        task: имя задачи (``"classification"``, ``"segmentation"``).
        format: человекочитаемый формат (``"image_folder"``,
            ``"img_mask_dirs"``, ``"img_mask_suffix"``).
        params: параметры для ``fml.train()`` (папки, суффиксы масок).
    """

    task: str
    format: str
    params: dict[str, Any] = field(default_factory=dict)
