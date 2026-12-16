"""Определение числа входных каналов модели.

Единственная точка правды на вопрос «сколько каналов ждёт модель на входе».
Используется в трёх местах:
- ``SegmentationNet`` (обучение): авто-выбор grayscale-пайплайна для 1-канальных моделей;
- ``SegmentationPredictor`` (инференс): конвертация RGB-входа в grayscale;
- ``tiled_predict_probs`` (тайловый инференс): та же конвертация и проверка mean/std.

Конвенция библиотеки: модель принимает «сырые» каналы, конвертация каналов
(RGB -> gray) выполняется пайплайном до модели, а не внутри неё.
"""
import torch.nn as nn


def get_model_in_channels(model) -> int | None:
    """
    Число входных каналов модели или None, если определить не удалось.

    Порядок определения:
    1. Шаблон segmentation_models: ``model.encoder._conv_stem.in_channels``
       (Unet/PSPNet/DeepLabV3+ и другие архитектуры smp);
    2. Универсальный fallback: ``in_channels`` первого ``Conv2d`` в обходе
       ``model.modules()`` (для ``nn.Sequential`` и кастомных моделей это
       входной свёрточный слой).

    Args:
        model: torch-модель (или None).

    Returns:
        int | None: число каналов; None — если ни шаблон smp, ни Conv2d не найдены.
    """
    if model is None:
        return None
    encoder = getattr(model, 'encoder', None)
    stem = getattr(encoder, '_conv_stem', None)
    if stem is not None:
        return int(stem.in_channels)
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return int(module.in_channels)
    return None
