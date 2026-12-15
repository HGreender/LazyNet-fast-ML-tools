from .base import TaskSpec
# segmentation регистрирует себя в TASK_REGISTRY при импорте
from .segmentation import SEGMENTATION_TASK, build_segmentation

__all__ = [
    "TaskSpec",
    "SEGMENTATION_TASK",
    "build_segmentation",
]