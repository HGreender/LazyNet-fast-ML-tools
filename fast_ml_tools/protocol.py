"""Единый контракт объектов задач, возвращаемых ``fml.train()``.

Все задачи (сегментация, классификация, …) возвращают объект одного базового
класса :class:`FastModel` с общим API: сериализуемый ``config``,
``save_config()``, нормализация путей. ``fit()``/``predict()`` реализует
каждая задача (сигнатуры предметно-специфичны), но семантика едина:
``fit()`` учит и сохраняет артефакты, ``predict()`` — папку входных данных.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fast_ml_tools.paths import PathArg, resolve_path

__all__ = ["FastModel"]


class FastModel:
    """Базовый класс всех задач ``fast-ml-tools``.

    Наследники задают атрибут ``task`` (имя в ``TASK_REGISTRY``) и реализуют
    ``_config_params()`` — сериализуемые параметры запуска.
    """

    #: имя задачи в TASK_REGISTRY; переопределяется в наследниках
    task: str = ""

    def __init__(self, base_dir: PathArg | None = None):
        # Базовая папка для относительных путей; нормализация — внутри библиотеки
        self.base_dir = Path(os.fspath(base_dir)) if base_dir is not None else None

    # ------------------------------------------------------------------ контракт задачи

    def fit(self, *args, **kwargs):
        """Обучение и сохранение артефактов; реализует наследник.

        Семантика едина для всех задач: ``fit()`` учит модель и сохраняет
        веса (+ ``run_config.json`` рядом с ними при ``auto_save_config``).
        Сигнатуры предметно-специфичны (пути, логирование).
        """
        raise NotImplementedError(
            f"{type(self).__name__} должен реализовать fit()")

    def predict(self, input_dir, output_dir=None, **kwargs):
        """Пакетный предикт папки входных данных; канон контракта всех задач.

        Реализация по умолчанию делегирует в ``predict_folder()``, если
        наследник его определил, — новая задача автоматически получает
        ``predict()`` без доп. кода. Наследник может переопределить с
        предметной сигнатурой (например, ``top_k`` для классификации).

        Канон контракта: ``fml.predict()`` и CLI зовут именно ``predict()``.
        """
        predict_folder = getattr(self, "predict_folder", None)
        if predict_folder is None:
            raise NotImplementedError(
                f"{type(self).__name__} должен реализовать predict() "
                f"или predict_folder()")
        if output_dir is None:
            return predict_folder(input_dir, **kwargs)
        return predict_folder(input_dir, output_dir=output_dir, **kwargs)

    # ------------------------------------------------------------------ пути

    def _resolve(self, path: PathArg | None) -> Path | None:
        """Нормализует путь: ``str | Path`` → ``Path`` относительно ``base_dir``."""
        return resolve_path(path, self.base_dir)

    # ------------------------------------------------------------------ конфиг

    @property
    def config(self):
        """Сериализуемый конфиг запуска (:class:`TrainConfig`)."""
        from fast_ml_tools.config import TrainConfig
        # from_params (а не конструктор) прогоняет значения через _jsonable:
        # Path → str, tuple → list — конфиг всегда JSON-совместим
        return TrainConfig.from_params(self.task, self._config_params())

    def save_config(self, path: PathArg = './fml_data/models/run_config.json'):
        """Сохраняет конфиг запуска в JSON (воспроизводимость).

        Позже запуск восстанавливается одной строкой::

            net2 = fml.from_config("runs/run_config.json", model_path="runs/best.pth")
        """
        resolved = self._resolve(path)
        if resolved is None:
            raise ValueError("save_config: путь не задан")
        os.makedirs(os.path.dirname(resolved) or '.', exist_ok=True)
        self.config.save(resolved)
        return resolved

    def _config_params(self) -> dict[str, Any]:
        """Сериализуемые параметры запуска; реализует наследник."""
        raise NotImplementedError(
            f"{type(self).__name__} должен реализовать _config_params()")
