from .base import TaskSpec
# segmentation и classification регистрируют себя в TASK_REGISTRY при импорте
from .segmentation import SEGMENTATION_TASK, build_segmentation
from .classification import (CLASSIFICATION_TASK,
                             build_classification,
                             ClassificationNet,
                             ClassDirsDataset)

__all__ = [
    "TaskSpec",
    "SEGMENTATION_TASK",
    "build_segmentation",
    "CLASSIFICATION_TASK",
    "build_classification",
    "ClassificationNet",
    "ClassDirsDataset",
]