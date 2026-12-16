from .base import TaskSpec
from .classification import (
                             CLASSIFICATION_TASK,
                             ClassDirsDataset,
                             ClassificationNet,
                             build_classification,
)

# segmentation и classification регистрируют себя в TASK_REGISTRY при импорте
from .segmentation import SEGMENTATION_TASK, build_segmentation

__all__ = [
    "TaskSpec",
    "SEGMENTATION_TASK",
    "build_segmentation",
    "CLASSIFICATION_TASK",
    "build_classification",
    "ClassificationNet",
    "ClassDirsDataset",
]
