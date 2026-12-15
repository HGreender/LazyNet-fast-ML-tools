"""Лёгкие реестры моделей, лоссов, задач и аугментаций.

Реестр — точка расширения библиотеки: новая модель/задача добавляется
декоратором, без изменения кода ядра (принцип open/closed).

Пример:
    from fast_ml_tools import register_model

    @register_model("my_vit_unet")
    def my_vit_unet(classes, activation=None):
        ...  # вернуть nn.Module
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any


class Registry:
    """Именованный реестр фабрик с доступом по строковому имени."""

    def __init__(self, kind: str):
        self.kind = kind  # для понятных ошибок: "model", "loss", "task", ...
        self._entries: dict[str, Callable] = {}
        self._aliases: dict[str, str] = {}

    def register(self, name: str | None = None, *, aliases: list[str] | None = None):
        """Декоратор регистрации фабрики под именем (по умолчанию — __name__)."""
        def decorator(factory: Callable) -> Callable:
            entry_name = name or factory.__name__
            if entry_name in self._entries or entry_name in self._aliases:
                raise ValueError(f"{self.kind} '{entry_name}' уже зарегистрирован")
            self._entries[entry_name] = factory
            for alias in aliases or []:
                self._aliases[alias] = entry_name
            return factory
        return decorator

    def get(self, name: str) -> Callable:
        key = self._aliases.get(name, name)
        if key not in self._entries:
            raise KeyError(
                f"Неизвестный {self.kind}: '{name}'. Доступны: {self.available()}"
            )
        return self._entries[key]

    def available(self) -> list[str]:
        return sorted(self._entries)

    def resolve(self, obj: Any) -> Any:
        """Строки резолвит через реестр; не-строки (кастомные объекты) — passthrough."""
        if obj is None or not isinstance(obj, str):
            return obj
        return self.get(obj)

    def __contains__(self, name: str) -> bool:
        return name in self._entries or name in self._aliases

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


MODEL_REGISTRY = Registry("model")
LOSS_REGISTRY = Registry("loss")
TASK_REGISTRY = Registry("task")
AUGMENTATION_REGISTRY = Registry("augmentation")