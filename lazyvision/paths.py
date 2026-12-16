"""Нормализация путей: публичный API принимает ``str | Path``, внутри — ``pathlib.Path``.

Пользователь может передавать пути как обычными строками, так и ``Path``-объектами;
опциональный ``base_dir`` позволяет писать относительные пути
(``"models/best_model.pth"``), которые резолвятся внутри относительно базовой папки.
Абсолютные пути всегда остаются как есть.
"""
from __future__ import annotations

import os
from pathlib import Path

# Тип аргумента-пути, принимаемый публичным API
PathArg = str | os.PathLike

__all__ = ["PathArg", "resolve_path", "resolve_path_list"]


def resolve_path(path: PathArg | None,
                 base_dir: PathArg | None = None) -> Path | None:
    """Превращает ``str | Path`` в ``pathlib.Path``.

    Args:
        path: путь (строка или Path); ``None`` — возвращается ``None``.
        base_dir: базовая папка. Относительный ``path`` объединяется с ней;
            абсолютный ``path`` возвращается без изменений.

    Returns:
        ``Path`` или ``None``.

    Пример::

        resolve_path("models/best_model.pth", base_dir="./runs")
        # → PosixPath('runs/models/best_model.pth')
        resolve_path("/abs/model.pth", base_dir="./runs")
        # → PosixPath('/abs/model.pth')
    """
    if path is None:
        return None
    p = Path(os.fspath(path))
    if base_dir is not None and not p.is_absolute():
        p = Path(os.fspath(base_dir)) / p
    return p


def resolve_path_list(paths: list[PathArg] | None,
                      base_dir: PathArg | None = None) -> list[Path] | None:
    """То же, что :func:`resolve_path`, но для списка путей (папок с данными)."""
    if paths is None:
        return None
    resolved = [resolve_path(p, base_dir) for p in paths]
    return [p for p in resolved if p is not None]
