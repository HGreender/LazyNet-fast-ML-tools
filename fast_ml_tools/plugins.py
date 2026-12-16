"""Обнаружение плагинов через entry points (importlib.metadata).

Сторонние пакеты могут регистрировать свои модели/лоссы/задачи, объявив
entry point группы ``fast_ml_tools`` в своём pyproject.toml::

    [project.entry-points."fast_ml_tools"]
    my_models = "my_package.models:register"

Функция ``register`` вызывается автоматически при импорте fast_ml_tools.
"""
from __future__ import annotations

from typing import Any

from loguru import logger

ENTRY_POINT_GROUP = "fast_ml_tools"



def discover_plugins() -> list[str]:
    """Находит и вызывает entry points группы ``fast_ml_tools``.

    Returns:
        Имена успешно загруженных плагинов.
    """
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover — Python < 3.8
        return []

    loaded = []
    try:
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:
        # совместимость со старым API importlib.metadata (возвращает dict)
        legacy_eps: Any = entry_points()
        eps = legacy_eps.get(ENTRY_POINT_GROUP, [])

    for ep in eps:
        try:
            ep.load()
            loaded.append(ep.name)
        except Exception as e:  # noqa: BLE001 — плагин не должен ронять импорт
            logger.warning(f"Плагин '{ep.name}' не загружен: {e}")
    return loaded
