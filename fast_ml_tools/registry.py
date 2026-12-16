"""Лёгкие реестры моделей, лоссов, задач и аугментаций.

Реестр — единственная точка расширения библиотеки: новая модель/лосс/задача
добавляется декоратором или декларативно, без изменения кода ядра (OCP).

Три способа зарегистрировать модель:

1. Декоратор над фабрикой с новым контрактом ``factory(ctx)`` (ctx: ModelContext).
2. Декоратор над старой фабрикой ``factory(classes, activation)`` — вызов
   адаптируется автоматически по сигнатуре (обратная совместимость).
3. Декларативно, без кода-фабрики — строка ``"module:attr"`` резолвится
   лениво при первом использовании::

       register_model("unet/efficientnet-b4", task="segmentation",
                      factory="fast_ml_tools.ml.models:efficientnetb4_unet",
                      in_channels=3, pretrained="imagenet")

Метаданные записи (``task``, ``in_channels``, ``pretrained`` и т.д.) позволяют
фильтровать сущности по задаче (``available("model", task=...)``), отсекать
несовместимые модели **до** обучения и показывать справку ``info(name)``.
"""
from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

__all__ = [
    "ModelContext",
    "Registry",
    "MODEL_REGISTRY",
    "LOSS_REGISTRY",
    "TASK_REGISTRY",
    "AUGMENTATION_REGISTRY",
]


@dataclass
class ModelContext:
    """Контекст создания модели: всё, что фабрика может о себе спросить.

    Единый контракт для новых фабрик (принимают ``ctx``). Старые фабрики
    ``factory(classes, activation)`` вызываются через адаптер по сигнатуре.

    Attributes:
        n_classes: число выходных классов/каналов предсказания.
        in_channels: число входных каналов (None — не задано/не важно).
        activation: активация выхода (None — логиты).
        pretrained: претренированность (``"imagenet"``, None — случайные веса).
        input_size: дефолтный размер входа ``(H, W)`` или None.
        extra: произвольные доп. параметры задачи.
    """

    n_classes: int = 1
    in_channels: int | None = None
    activation: str | None = None
    pretrained: str | None = None
    input_size: tuple | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_classes": self.n_classes,
            "in_channels": self.in_channels,
            "activation": self.activation,
            "pretrained": self.pretrained,
            "input_size": self.input_size,
            **self.extra,
        }


def _import_factory(spec: str) -> Callable:
    """Лениво резолвит строку ``"module.path:attr"`` в объект."""
    if ":" not in spec:
        raise ValueError(
            f"Декларативная фабрика должна быть строкой 'module:attr', получено: {spec!r}")
    module_path, attr = spec.split(":", 1)
    module = importlib.import_module(module_path)
    try:
        return cast(Callable, getattr(module, attr))
    except AttributeError as e:
        raise AttributeError(
            f"Модуль '{module_path}' не содержит атрибут '{attr}'") from e


def _call_factory(factory: Callable,
                  ctx: ModelContext | None,
                  call_kwargs: dict[str, Any],
                  contract: str | None = None) -> Any:
    """Вызывает фабрику, адаптируясь к её контракту.

    Контракт задаётся ЯВНО метаданными записи (``contract="ctx"`` /
    ``contract="legacy"``) или, если он не задан, определяется эвристикой
    сигнатуры:
      1. ``contract="ctx"`` / ``factory(ctx)``  — новый контракт с ModelContext;
      2. ``contract="legacy"`` / ``factory(classes, activation)`` — legacy-контракт;
      3. иначе — ``factory(**call_kwargs)`` (лоссы и т.п.).

    Явный ``contract`` приоритетнее эвристики: фабрика с параметром по имени
    ``classes``, не являющаяся legacy, больше не классифицируется неверно.
    """
    if isinstance(factory, str):
        factory = _import_factory(factory)

    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(factory).parameters
    except (ValueError, TypeError):  # builtins/C-объекты без сигнатуры
        params = {}

    if contract is None:
        if "ctx" in params:
            contract = "ctx"
        elif "classes" in params or "activation" in params:
            contract = "legacy"

    if contract == "ctx":
        return factory(ctx)

    if contract == "legacy":
        # legacy-контракт: явный classes из call_kwargs приоритетнее ctx.n_classes,
        # т.к. старые фабрики ожидают список имён классов (делают len(classes)).
        classes_arg = (call_kwargs["classes"] if "classes" in call_kwargs
                       else (ctx.n_classes if ctx is not None else 1))
        activation = (call_kwargs["activation"] if "activation" in call_kwargs
                      else (ctx.activation if ctx is not None else None))
        kwargs: dict[str, Any] = {}
        if "classes" in params:
            kwargs["classes"] = classes_arg
        if "activation" in params:
            kwargs["activation"] = activation
        return factory(**kwargs)

    merged = dict(call_kwargs)
    if ctx is not None:
        merged.setdefault("classes", ctx.n_classes)
    return factory(**merged)


class Registry:
    """Именованный реестр фабрик с доступом по строковому имени.

    Записи несут метаданные (``task``, ``factory`` и др.), поэтому реестр
    умеет фильтровать сущности по задаче: ``available("model", task=...)``.
    """

    def __init__(self, kind: str):
        self.kind = kind  # для понятных ошибок: "model", "loss", "task", ...
        self._entries: dict[str, Callable | str] = {}
        self._aliases: dict[str, str] = {}
        self._metadata: dict[str, dict[str, Any]] = {}
        self._resolved: dict[str, Callable] = {}  # кэш строковых импортов

    def register(self, name: str | None = None, *,
                 aliases: list[str] | None = None,
                 overwrite: bool = False, **metadata: Any):
        """Декоратор регистрации фабрики под именем (по умолчанию — __name__).

        Фабрика может быть callable или строкой ``"module:attr"`` (ленивая
        декларативная регистрация). Именованные аргументы ``**metadata``
        (``task``, ``in_channels``, ``pretrained``, ``contract`` и т.д.)
        сохраняются с записью.

        ``overwrite=True`` — разрешает повторную регистрацию имени (замена
        записи; актуально для плагинов и hot-reload), по умолчанию повтор
        запрещён.
        """
        def decorator(factory: Callable | str) -> Callable | str:
            entry_name = name or (factory.__name__ if callable(factory)
                                  else factory.rsplit(":", 1)[-1])
            if entry_name in self._entries or entry_name in self._aliases:
                if not overwrite:
                    raise ValueError(f"{self.kind} '{entry_name}' уже зарегистрирован")
            self._entries[entry_name] = factory
            self._metadata[entry_name] = dict(metadata)
            self._resolved.pop(entry_name, None)  # сброс кэша строкового импорта
            for alias in aliases or []:
                self._aliases[alias] = entry_name
            return factory
        return decorator

    def add(self, name: str, factory: Callable | str,
            overwrite: bool = False, **metadata: Any):
        """Императивная регистрация (без декоратора); ``overwrite`` — как в register."""
        if name in self._entries or name in self._aliases:
            if not overwrite:
                raise ValueError(f"{self.kind} '{name}' уже зарегистрирован")
        self._entries[name] = factory
        self._metadata[name] = dict(metadata)
        self._resolved.pop(name, None)  # сброс кэша строкового импорта
        return factory

    def _key(self, name: str) -> str:
        key = self._aliases.get(name, name)
        if key not in self._entries:
            raise KeyError(
                f"Неизвестный {self.kind}: '{name}'. Доступны: {self.available()}"
            )
        return key

    def get(self, name: str) -> Callable:
        """Возвращает фабрику; строковые ``"module:attr"`` резолвит лениво (с кэшем)."""
        key = self._key(name)
        entry = self._entries[key]
        if isinstance(entry, str):
            if key not in self._resolved:
                self._resolved[key] = _import_factory(entry)
            return self._resolved[key]
        return entry

    def create(self, name: str,
               ctx: ModelContext | None = None,
               **call_kwargs: Any) -> Any:
        """Создаёт объект, вызывая фабрику с учётом её контракта (см. _call_factory).

        Контракт берётся из метаданных записи (``contract="ctx"`` /
        ``"legacy"``); если не задан — определяется эвристикой сигнатуры.
        """
        key = self._key(name)
        contract = self._metadata.get(key, {}).get("contract")
        return _call_factory(self.get(name), ctx, call_kwargs, contract=contract)

    def available(self, task: str | None = None) -> list[str]:
        """Имена записей; при заданной ``task`` — только совместимые с ней.

        Фильтрация: запись проходит, если её метаданные содержат ``task``
        равный заданному, либо поле ``task`` вообще не задано (кастомные
        записи без метаданных видны всегда).
        """
        names = sorted(self._entries)
        if task is None:
            return names
        return [n for n in names
                if self._metadata.get(n, {}).get("task") in (None, task)]

    def get_metadata(self, name: str) -> dict[str, Any]:
        """Метаданные записи (task, factory и др.); пусто — для неизвестных."""
        key = self._aliases.get(name, name)
        return dict(self._metadata.get(key, {}))

    def info(self, name: str) -> dict[str, Any]:
        """Справка о записи: имя, тип сущности, фабрика и все метаданные."""
        key = self._aliases.get(name, name)
        if key not in self._entries:
            raise KeyError(
                f"Неизвестный {self.kind}: '{name}'. Доступны: {self.available()}"
            )
        entry = self._entries[key]
        factory_source = (entry if isinstance(entry, str)
                          else getattr(entry, "__name__", repr(entry)))
        return {
            "name": key,
            "kind": self.kind,
            "factory": factory_source,
            **self._metadata.get(key, {}),
        }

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
