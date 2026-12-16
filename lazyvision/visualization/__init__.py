"""Визуализация: ленивая загрузка подмодулей (PEP 562).

``import lazyvision.visualization`` не тянет matplotlib/cv2 — подмодули
загружаются при первом обращении к имени функции.
"""
_LAZY_ATTRS = {
    "create_overlay_cv2": ("lazyvision.visualization.images", "create_overlay_cv2"),
    "show_n_augmentations": ("lazyvision.visualization.images", "show_n_augmentations"),
    "show_segmentation": ("lazyvision.visualization.images", "show_segmentation"),
    "plot_epochs_data": ("lazyvision.visualization.plots", "plot_epochs_data"),
    "merge_concatenations_by_name": (
        "lazyvision.visualization.concats", "merge_concatenations_by_name"),
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    """Ленивая загрузка функций визуализации (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'lazyvision.visualization' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
