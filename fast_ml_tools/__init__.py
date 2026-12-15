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
    load,
    predict,
    register_augmentation,
    register_loss,
    register_model,
    register_task,
    train,
)
from .tasks import TaskSpec
from ._version import __version__


__all__ = [
    'LazyNet',
    'LazyNetOptuna',
    # фасад
    'train',
    'load',
    'predict',
    'available',
    # расширение
    'register_model',
    'register_loss',
    'register_task',
    'register_augmentation',
    'TaskSpec',
    # реестры
    'MODEL_REGISTRY',
    'LOSS_REGISTRY',
    'TASK_REGISTRY',
    'AUGMENTATION_REGISTRY',
    '__version__',
]
