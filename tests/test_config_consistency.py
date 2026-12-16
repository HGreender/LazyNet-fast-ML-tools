"""Тест-страж консистентности: SegmentationConfig ↔ SegmentationNet.

``SegmentationConfig`` — единственный источник правды для параметров запуска:
конструктор ``SegmentationNet`` выводит свои дефолты из схемы
(``segmentation_defaults()``), конфиг сериализуется через ``_config_params()``.
Тест сверяет *эффективные* дефолты объекта, собранного по умолчанию, со схемой —
любое расхождение (параметр добавили в одно место, забыли в другом; в
конструкторе захардкодили дефолт вместо вывода из схемы) — явная ошибка CI.
"""
import inspect
from dataclasses import fields

import pytest

from fast_ml_tools.config import SegmentationConfig, segmentation_defaults
from fast_ml_tools.tasks.segmentation import SegmentationNet


def test_all_config_fields_exist_in_segmentationnet_signature():
    """Каждое поле схемы конфига есть в сигнатуре SegmentationNet (иначе не сериализуется)."""
    sig = inspect.signature(SegmentationNet.__init__)
    missing = [f.name for f in fields(SegmentationConfig)
               if f.name not in sig.parameters]
    assert not missing, (
        f"Поля SegmentationConfig отсутствуют в сигнатуре SegmentationNet: {missing}. "
        "Добавьте параметр в конструктор SegmentationNet.")


def test_effective_defaults_match_config():
    """Объект по умолчанию имеет дефолты схемы SegmentationConfig (дефолты выводятся из неё)."""
    net = SegmentationNet()
    mismatches = []
    for name, default in segmentation_defaults().items():
        actual = getattr(net, name, None)
        if actual != default:
            mismatches.append(f"{name}: config={default!r} vs net={actual!r}")
    assert not mismatches, (
        "Дефолты SegmentationConfig и SegmentationNet разошлись: "
        + "; ".join(mismatches))


def test_from_config_classmethod_with_overrides():
    """SegmentationNet.from_config(cfg, **overrides): overrides приоритетнее конфига."""
    cfg = SegmentationConfig(image_size=(64, 64), train_val_seed=7)
    net = SegmentationNet.from_config(cfg, train_val_seed=3)
    assert net.image_size == (64, 64)  # из конфига
    assert net.train_val_seed == 3     # override приоритетнее конфига
    assert net.epochs == segmentation_defaults()["epochs"]  # дефолт из схемы


def test_from_config_accepts_dict_and_rejects_unknown_fields():
    """Dict-вход работает; опечатка в имени поля — явная ошибка."""
    net = SegmentationNet.from_config({"image_size": (64, 64)})
    assert net.image_size == (64, 64)
    with pytest.raises(ValueError, match="Неизвестные поля"):
        SegmentationNet.from_config({"epochss": 5})
