"""Сериализуемый конфиг запуска: воспроизводимость экспериментов.

``SegmentationConfig`` — схема параметров сегментационного запуска:
единственный источник правды и для сериализуемых полей (``_CONFIG_FIELDS``),
и для дефолтов конструктора ``SegmentationNet`` (``segmentation_defaults()``):
добавить параметр запуска = одна строка в датаклассе. ``TrainConfig`` — плоское
отображение параметров любого запуска (задача + params) в JSON: позволяет
сохранить запуск рядом с весами и восстановить его через ``lv.from_config()``.
"""
from __future__ import annotations

import json
import os
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any

from lazyvision.paths import PathArg

__all__ = ["SegmentationConfig", "TrainConfig", "segmentation_defaults", "_CONFIG_FIELDS"]


@dataclass
class SegmentationConfig:
    """Схема сериализуемых параметров сегментационного запуска.

    Единственный источник правды для параметров запуска сегментации:
    список сериализуемых полей (``_CONFIG_FIELDS`` выводится отсюда)
    и дефолты конструктора ``SegmentationNet`` (``segmentation_defaults()``
    выводится отсюда же — дублирования дефолтов между схемой и конструктором нет).
    Имена полей совпадают с атрибутами ``SegmentationNet`` — конфиг
    сериализуется через ``SegmentationNet._config_params()``.
    """

    model_name: str | None = None
    loss_name: str | None = None
    model_path: PathArg | None = None
    train_img_dirs: list[PathArg] | None = None
    train_mask_dirs: list[PathArg] | None = None
    val_img_dirs: list[PathArg] | None = None
    val_mask_dirs: list[PathArg] | None = None
    mask_suffix: str | list[str] = "_mask"
    # COCO: JSON-аннотации → бинарные маски. coco_ann_file взаимоисключен
    # с train_img_dirs/train_mask_dirs (пары строятся из аннотаций);
    # coco_masks_dir — куда рендерить маски (по умолчанию <папка_аннотаций>/coco_masks)
    coco_ann_file: PathArg | None = None
    coco_image_dir: PathArg | None = None
    coco_categories: list[str | int] | None = None
    coco_masks_dir: PathArg | None = None
    image_size: tuple = (512, 512)
    tile_size: int | None = None
    tile_stride: int | float | None = None
    tile_mode: str = "random"
    crops_per_page: int = 1
    positive_crop_prob: float = 0.5
    tile_pad_value: int = 0
    tile_stitch_mode: str = "mean"
    train_ratio: float = 0.8
    train_val_seed: int = 42
    early_stopping_threshold: int = 10
    epochs: int = 100
    batch_size: int = 4
    lr: float = 2.5e-4
    lr_patience: int = 8
    lr_factor: float = 0.2
    weight_decay: float = 1e-4
    device_id: int = 0
    num_workers: int = 0
    classes: list = field(default_factory=lambda: ['target_class'])
    metric_names: list | None = None
    stratify_by_mask: bool = True
    min_pixels_threshold: int = 10
    positive_weight: float = 1.0

    def to_kwargs(self) -> dict[str, Any]:
        """Параметры конструктора ``SegmentationNet`` (для ``from_config``)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}


def segmentation_defaults() -> dict[str, Any]:
    """Дефолты полей ``SegmentationConfig`` — единственный источник дефолтов запуска.

    Конструктор ``SegmentationNet`` выводит свои дефолты отсюда
    (дублирования дефолтов между схемой и конструктором нет);
    тест-страж сверяет эффективные дефолты готового объекта с этой схемой.
    """
    out: dict[str, Any] = {}
    for f in fields(SegmentationConfig):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
        else:
            out[f.name] = None
    return out


# Поля, которые сериализуются в TrainConfig — выводятся из схемы задачи
# (единственный источник правды: SegmentationConfig)
_CONFIG_FIELDS = tuple(f.name for f in fields(SegmentationConfig))


@dataclass
class TrainConfig:
    """Снимок параметров запуска для воспроизведения.

    Пример::

        cfg = TrainConfig.from_net(net)
        cfg.save("runs/exp1/config.json")
        net2 = TrainConfig.load("runs/exp1/config.json").build()  # новый SegmentationNet
    """

    task: str = "segmentation"
    params: dict[str, Any] = field(default_factory=dict)

    # --- конструкторы ---
    @classmethod
    def from_net(cls, net, task: str = "segmentation") -> TrainConfig:
        """Снимает сериализуемые параметры с объекта задачи (SegmentationNet и др.).

        Предпочтительно через контракт ``FastModel._config_params()`` —
        работает для любой задачи; fallback — перебор ``_CONFIG_FIELDS``.
        """
        if hasattr(net, "_config_params"):
            params = {k: cls._jsonable(v) for k, v in net._config_params().items()}
        else:
            params = {}
            for name in _CONFIG_FIELDS:
                if hasattr(net, name):
                    params[name] = cls._jsonable(getattr(net, name))
        # tuple -> list для JSON-совместимости
        if isinstance(params.get("image_size"), tuple):
            params["image_size"] = list(params["image_size"])
        return cls(task=getattr(net, "task", None) or task, params=params)

    @classmethod
    def from_params(cls, task: str, params: dict) -> TrainConfig:
        """Конфиг из произвольных сериализуемых параметров задачи."""
        return cls(task=task,
                   params={k: cls._jsonable(v) for k, v in params.items()})

    @staticmethod
    def _jsonable(value: Any) -> Any:
        """Path → str (рекурсивно для списков): пути нормализованы внутри,
        но в JSON хранятся строками — конфиг остаётся переносимым."""
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (list, tuple)):
            return [TrainConfig._jsonable(v) for v in value]
        return value

    # --- сериализация ---
    def to_dict(self) -> dict:
        return {"task": self.task, "params": self.params}

    def save(self, path: PathArg):
        path = Path(os.fspath(path))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: PathArg) -> TrainConfig:
        with open(os.fspath(path), encoding="utf-8") as f:
            data = json.load(f)
        return cls(task=data.get("task", "segmentation"), params=data.get("params", {}))

    # --- восстановление ---
    def build(self, **overrides):
        """Восстанавливает объект через фасад lv.train() с сохранёнными параметрами."""
        from lazyvision.api import train

        params = dict(self.params)
        # image_size обратно в tuple (SegmentationNet ожидает tuple)
        if isinstance(params.get("image_size"), list):
            params["image_size"] = tuple(params["image_size"])
        params.update(overrides)

        model = params.pop("model_name", None)
        loss = params.pop("loss_name", None)
        return train(task=self.task, model=model, loss=loss, **params)
