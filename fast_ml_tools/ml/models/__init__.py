"""Фабрики моделей: ленивая загрузка подмодулей (PEP 562).

``import fast_ml_tools.ml.models`` не тянет segmentation-models-pytorch —
фабрики загружаются при первом обращении к имени (в т.ч. из декларативных
«module:attr»-ссылок реестра в api.py).
"""
_LAZY_ATTRS = {
    "efficientnetb4_unet": ("fast_ml_tools.ml.models.create_model", "efficientnetb4_unet"),
    "efficientnetb4_unet_1_channel": (
        "fast_ml_tools.ml.models.create_model", "efficientnetb4_unet_1_channel"),
    "efficientnetb4_unetpp": ("fast_ml_tools.ml.models.create_model", "efficientnetb4_unetpp"),
    "efficientnetb4_unetpp_1_channel": (
        "fast_ml_tools.ml.models.create_model", "efficientnetb4_unetpp_1_channel"),
}

__all__ = sorted(_LAZY_ATTRS)


def __getattr__(name: str):
    """Ленивая загрузка фабрик моделей (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(
        f"module 'fast_ml_tools.ml.models' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
