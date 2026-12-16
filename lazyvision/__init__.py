"""Публичный API lazyvision.

Модуль лёгкий: torch/cv2/smp/albumentations НЕ импортируются при импорте
пакета — тяжёлые классы (``SegmentationNet``, ``SegmentationPredictor``,
``ClassificationNet``) подгружаются лениво через ``__getattr__`` (PEP 562).

Базовая установка требует только numpy+tqdm+loguru; полный стек доустанавливается
extras'ами: ``pip install lazyvision[seg]`` / ``[classify]`` / ``[all]``.
"""
import sys

from loguru import logger

from . import run_meta
from ._version import __version__
from .api import (
    RunResult,
    available,
    from_config,
    info,
    load,
    predict,
    register_augmentation,
    register_loss,
    register_model,
    register_task,
    run,
    train,
)
from .config import SegmentationConfig, TrainConfig
from .data.detectors import FormatDetector, register_detector
from .paths import PathArg, resolve_path, resolve_path_list
from .plugins import discover_plugins
from .registry import (
    AUGMENTATION_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    TASK_REGISTRY,
    ModelContext,
)
from .tasks import TaskSpec


# --- Логирование пакета -------------------------------------------------------
# Все модули библиотеки используют синглтон loguru (from loguru import logger).
# При импорте пакета ставится единый stderr-хендлер уровня INFO в формате
# "{message}" — прогресс обучения виден из коробки. sys.stderr резолвится
# в момент записи (friendly к pytest). ВНИМАНИЕ: logger.remove() сбрасывает
# хендлеры, которые приложение настроило ДО импорта пакета — настраивайте
# loguru после `import lazyvision` или перенастраивайте хендлеры сами
# (например: logger.remove(); logger.add(sys.stderr, level="WARNING")).
def _stderr_sink(message) -> None:
    """Sink loguru: пишет сообщение в stderr (резолвится в момент записи —
    friendly к pytest)."""
    sys.stderr.write(str(message))


logger.remove()
logger.add(
    _stderr_sink,
    level="INFO",
    format="{message}",
)

# Сторонние пакеты, объявившие entry point группы "lazyvision",
# регистрируют свои модели/лоссы/задачи автоматически
discover_plugins()

__all__ = [
    'SegmentationNet',
    'SegmentationOptuna',
    # фасад
    'train',
    'load',
    'predict',
    'run',
    'RunResult',
    'from_config',
    'available',
    'info',
    # расширение
    'register_model',
    'register_loss',
    'register_task',
    'register_augmentation',
    'register_detector',
    'discover_plugins',
    'TaskSpec',
    'ModelContext',
    'FormatDetector',
    # задачи
    'ClassificationNet',
    'ClassDirsDataset',
    # инфраструктура
    'TrainConfig',
    'SegmentationConfig',
    'SegmentationPredictor',
    'Engine',
    'run_meta',
    'resolve_path',
    'resolve_path_list',
    'PathArg',
    # реестры
    'MODEL_REGISTRY',
    'LOSS_REGISTRY',
    'TASK_REGISTRY',
    'AUGMENTATION_REGISTRY',
    '__version__',
]

# Тяжёлые классы подгружаются лениво (PEP 562): import lazyvision не тянет
# torch/cv2/smp — базовая установка остаётся лёгкой.
_LAZY_ATTRS = {
    "SegmentationNet": ("lazyvision.tasks.segmentation.net", "SegmentationNet"),
    "SegmentationOptuna": ("lazyvision.tasks.segmentation.optuna", "SegmentationOptuna"),
    "SegmentationPredictor": ("lazyvision.inference", "SegmentationPredictor"),
    "ClassificationNet": ("lazyvision.tasks.classification", "ClassificationNet"),
    "ClassDirsDataset": ("lazyvision.ml.datasets.classification", "ClassDirsDataset"),
    "Engine": ("lazyvision.engine", "Engine"),
}


def __getattr__(name: str):
    """Ленивая загрузка тяжёлых классов (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(f"module 'lazyvision' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
