"""Аугментации классификации (ImageNet-нормализация).

Вынесено из ``tasks/classification.py`` в ``fast_ml_tools.ml.augmentations``:
аугментации — ресурс, не зависящий от задачи. albumentations импортируется
лениво внутри функции, поэтому модуль лёгкий на импорте.
"""
from __future__ import annotations

__all__ = ["get_classification_augmentation"]


def get_classification_augmentation(phase: str = 'train',
                                    size: tuple[int, int] = (224, 224)):
    """Аугментации классификации (ImageNet-нормализация); phase='valid' — без ауг."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    transforms = [A.Resize(size[0], size[1])]
    if phase == 'train':
        transforms += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.1)]
    transforms += [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]
    return A.Compose(transforms)
