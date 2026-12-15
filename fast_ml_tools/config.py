"""Сериализуемый конфиг запуска: воспроизводимость экспериментов.

TrainConfig — плоское отображение параметров LazyNet в JSON. Позволяет
сохранить запуск рядом с весами и восстановить его через fml.from_config().
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from fast_ml_tools.paths import PathArg


# Поля, которые сериализуются в TrainConfig (имена атрибутов LazyNet)
_CONFIG_FIELDS = (
    "model_name", "loss_name", "model_path",
    "train_img_dirs", "train_mask_dirs", "val_img_dirs", "val_mask_dirs",
    "mask_suffix", "image_size", "tile_size", "tile_stride", "tile_mode",
    "crops_per_page", "positive_crop_prob", "tile_pad_value", "tile_stitch_mode",
    "train_ratio", "train_val_seed", "early_stopping_threshold", "epochs",
    "batch_size", "lr", "lr_patience", "lr_factor", "weight_decay",
    "device_id", "num_workers", "classes", "metric_names",
    "stratify_by_mask", "min_pixels_threshold", "positive_weight",
)


@dataclass
class TrainConfig:
    """Снимок параметров запуска для воспроизведения.

    Пример::

        cfg = TrainConfig.from_lazy_net(net)
        cfg.save("runs/exp1/config.json")
        net2 = TrainConfig.load("runs/exp1/config.json").build()  # новый LazyNet
    """

    task: str = "segmentation"
    params: dict[str, Any] = field(default_factory=dict)

    # --- конструкторы ---
    @classmethod
    def from_lazy_net(cls, net, task: str = "segmentation") -> "TrainConfig":
        """Снимает сериализуемые параметры с объекта LazyNet."""
        params = {}
        for name in _CONFIG_FIELDS:
            if hasattr(net, name):
                params[name] = cls._jsonable(getattr(net, name))
        # tuple -> list для JSON-совместимости
        if isinstance(params.get("image_size"), tuple):
            params["image_size"] = list(params["image_size"])
        return cls(task=task, params=params)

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
    def load(cls, path: PathArg) -> "TrainConfig":
        with open(os.fspath(path), "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(task=data.get("task", "segmentation"), params=data.get("params", {}))

    # --- восстановление ---
    def build(self, **overrides):
        """Восстанавливает объект через фасад fml.train() с сохранёнными параметрами."""
        from fast_ml_tools.api import train

        params = dict(self.params)
        # image_size обратно в tuple (LazyNet ожидает tuple)
        if isinstance(params.get("image_size"), list):
            params["image_size"] = tuple(params["image_size"])
        params.update(overrides)

        model = params.pop("model_name", None)
        loss = params.pop("loss_name", None)
        return train(task=self.task, model=model, loss=loss, **params)