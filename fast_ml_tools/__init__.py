"""Публичный API fast-ml-tools.

Модуль лёгкий: torch/cv2/smp/albumentations НЕ импортируются при импорте
пакета — тяжёлые классы (``SegmentationNet``, ``SegmentationPredictor``,
``ClassificationNet``) подгружаются лениво через ``__getattr__`` (PEP 562).

Базовая установка требует только numpy+tqdm; полный стек доустанавливается
extras'ами: ``pip install fast-ml-tools[seg]`` / ``[classify]`` / ``[all]``.
"""
import logging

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
# Все модули библиотеки логируют через дочерние логгеры "fast_ml_tools"
# (fast_ml_tools.engine, fast_ml_tools.inference, ...). По умолчанию ставится
# stderr-хендлер уровня INFO — прогресс обучения виден из коробки. Для
# интеграции со своей системой логирования добавьте хендлер в этот логгер
# или измените уровень: logging.getLogger("fast_ml_tools").setLevel(WARNING).
logger = logging.getLogger("fast_ml_tools")
if not logger.handlers:

    class _StderrHandler(logging.StreamHandler):
        """Хендлер, разрешающий sys.stderr в момент emit (friendly к pytest)."""

        @property
        def stream(self):
            import sys
            return sys.stderr

        @stream.setter
        def stream(self, value):
            pass  # поток резолвится динамически; присваивание игнорируется

    _handler = _StderrHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

# Сторонние пакеты, объявившие entry point группы "fast_ml_tools",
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

# Тяжёлые классы подгружаются лениво (PEP 562): import fast_ml_tools не тянет
# torch/cv2/smp — базовая установка остаётся лёгкой.
_LAZY_ATTRS = {
    "SegmentationNet": ("fast_ml_tools.tasks.segmentation.net", "SegmentationNet"),
    "SegmentationOptuna": ("fast_ml_tools.tasks.segmentation.optuna", "SegmentationOptuna"),
    "SegmentationPredictor": ("fast_ml_tools.inference", "SegmentationPredictor"),
    "ClassificationNet": ("fast_ml_tools.tasks.classification", "ClassificationNet"),
    "ClassDirsDataset": ("fast_ml_tools.ml.datasets.classification", "ClassDirsDataset"),
    "Engine": ("fast_ml_tools.engine", "Engine"),
}


def __getattr__(name: str):
    """Ленивая загрузка тяжёлых классов (PEP 562)."""
    if name in _LAZY_ATTRS:
        import importlib
        module_path, attr = _LAZY_ATTRS[name]
        value = getattr(importlib.import_module(module_path), attr)
        globals()[name] = value  # кэш: повторные обращения минуют __getattr__
        return value
    raise AttributeError(f"module 'fast_ml_tools' has no attribute '{name}'")


def __dir__():
    return sorted(set(globals()) | set(__all__))
