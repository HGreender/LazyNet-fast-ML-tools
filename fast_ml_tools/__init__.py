from .lazy.lazy import LazyNet
from .lazy.lazy_optuna import LazyNetOptuna
from .registry import (
    AUGMENTATION_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    TASK_REGISTRY,
)
from .api import (
    available,
    from_config,
    load,
    predict,
    register_augmentation,
    register_loss,
    register_model,
    register_task,
    train,
)
from .config import TrainConfig
from .inference import SegmentationPredictor
from .paths import PathArg, resolve_path, resolve_path_list
from .plugins import discover_plugins
from .tasks import (TaskSpec,
                    ClassificationNet,
                    ClassDirsDataset)
from ._version import __version__

# Сторонние пакеты, объявившие entry point группы "fast_ml_tools",
# регистрируют свои модели/лоссы/задачи автоматически
discover_plugins()

__all__ = [
    'LazyNet',
    'LazyNetOptuna',
    # фасад
    'train',
    'load',
    'predict',
    'from_config',
    'available',
    # расширение
    'register_model',
    'register_loss',
    'register_task',
    'register_augmentation',
    'discover_plugins',
    'TaskSpec',
    # задачи
    'ClassificationNet',
    'ClassDirsDataset',
    # инфраструктура
    'TrainConfig',
    'SegmentationPredictor',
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
