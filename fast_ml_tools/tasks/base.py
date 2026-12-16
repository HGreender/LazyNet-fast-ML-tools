"""Базовое описание задачи для реестра задач."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskSpec:
    """Описание задачи: дефолты + builder готового к работе объекта.

    Новая задача (classification, pose, VAE, diffusion, LLM, ...) добавляется так:

    1. Описать builder — функцию ``builder(model, loss, **kwargs)``, которая
       создаёт и возвращает объект с API ``fit()`` / ``predict_*()``
       (например, обёртку над своим трейнером).
    2. Зарегистрировать спецификацию::

           from fast_ml_tools import register_task
           from fast_ml_tools.tasks import TaskSpec

           register_task("pose")(TaskSpec(
               name="pose",
               description="Pose estimation по папке с изображениями и JSON-ключевыми точками",
               default_model="hrnet_w32",
               default_loss="wingloss",
               builder=build_pose,
           ))

    3. Всё остальное работает автоматически: ``fml.train(task="pose", ...)``.
    """

    name: str
    description: str = ""
    default_model: str | None = None
    default_loss: str | None = None
    builder: Callable[..., Any] | None = None
    tags: list[str] = field(default_factory=list)
    #: Гиперпараметры задачи по умолчанию (epochs, lr, batch_size, ...).
    #: ``fml.train()`` мержит: ``defaults < config.params/autodetect < явные
    #: overrides`` — новая задача получает осмысленные дефолты из одного места.
    defaults: dict[str, Any] = field(default_factory=dict)
