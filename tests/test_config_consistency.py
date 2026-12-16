"""Тест-страж консистентности: SegmentationConfig ↔ конструктор SegmentationNet.

Схема конфига и конструктор «зеркалят» друг друга (параметры запуска).
Раньше расхождение дефолтов могло пройти молча (параметр добавили в одно
место, забыли в другом). Этот тест делает расхождение явной ошибкой CI.
"""
import inspect
from dataclasses import MISSING, fields

from fast_ml_tools.config import SegmentationConfig
from fast_ml_tools.tasks.segmentation import SegmentationNet


def _config_defaults() -> dict:
    out = {}
    for f in fields(SegmentationConfig):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
    return out


def test_all_config_fields_exist_in_segmentationnet_signature():
    """Каждое поле схемы конфига есть в сигнатуре SegmentationNet (иначе не сериализуется)."""
    sig = inspect.signature(SegmentationNet.__init__)
    missing = [f.name for f in fields(SegmentationConfig)
               if f.name not in sig.parameters]
    assert not missing, (
        f"Поля SegmentationConfig отсутствуют в сигнатуре SegmentationNet: {missing}. "
        "Добавьте параметр в конструктор SegmentationNet.")


def test_segmentation_config_defaults_match_segmentationnet():
    """Дефолты схемы конфига совпадают с дефолтами конструктора SegmentationNet."""
    sig_defaults = {
        name: p.default
        for name, p in inspect.signature(SegmentationNet.__init__).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    mismatches = []
    for name, default in _config_defaults().items():
        if name in sig_defaults and sig_defaults[name] != default:
            mismatches.append(
                f"{name}: config={default!r} vs SegmentationNet={sig_defaults[name]!r}")
    assert not mismatches, (
        "Дефолты SegmentationConfig и SegmentationNet разошлись: " + "; ".join(mismatches))
