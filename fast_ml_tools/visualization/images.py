"""Визуализация сегментации: overlay-маски и панели сравнения (matplotlib).

create_overlay_cv2 — цветное наложение маски только на область объекта;
show_segmentation — панель «оригинал | маска | overlay»;
show_n_augmentations — сетка аугментаций пары image+mask.
"""
import os
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from fast_ml_tools.ml.augmentations import get_imagenet_encoder_augmentation

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def create_overlay_cv2(image_rgb: np.ndarray, binary_mask: np.ndarray, color=(0, 255, 0), alpha=0.3):
    """
    Накладывает цветную маску только на область патологии,
    не затемняя фон.
    """
    if binary_mask.dtype != np.uint8:
        binary_mask = (binary_mask > 0).astype(np.uint8)

    h, w = image_rgb.shape[:2]

    # 1. Создаем копию изображения
    overlay = image_rgb.copy()

    # 2. Находим индексы, где есть маска
    indices = np.where(binary_mask > 0)

    if indices[0].size > 0:
        # 3. Создаем цветные пиксели только для этих областей
        # Цвет пикселя = Оригинал * (1-alpha) + Color * alpha
        original_pixels = overlay[indices].astype(np.float32)
        color_pixels = np.array(color, dtype=np.float32)

        blended = (original_pixels * (1 - alpha) + color_pixels * alpha).astype(np.uint8)

        # 4. Записываем обратно
        overlay[indices] = blended

    return overlay


def show_segmentation(image_rgb, binary_mask, save_path=None, is_show = True):
    """
    Универсальная функция визуализации сегментации.

    Args:
        :param image_rgb (np.array): Оригинальное изображение в RGB.
        :param binary_mask (np.array): Бинарная маска предсказания.
        :param save_path (str, optional): Путь для сохранения изображения.
        :param is_show: Флаг для отображения
    """
    plt.figure(figsize=(18, 6))

    # 1. Original
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(image_rgb)
    plt.axis('off')

    # 2. Mask
    plt.subplot(1, 3, 2)
    plt.title("Predicted Mask")
    plt.imshow(binary_mask, cmap='gray')
    plt.axis('off')

    # 3. Overlay
    plt.subplot(1, 3, 3)
    plt.title("Overlay")

    overlay = create_overlay_cv2(
        image_rgb,
        binary_mask,
        (255, 0, 0),
        0.3
    )
    plt.imshow(overlay)
    plt.axis('off')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    if is_show:
        plt.show()

    plt.close('all')


def show_n_augmentations(
        image_path,
        mask_path,
        augmentation_fn: Any = get_imagenet_encoder_augmentation,
        n_samples=3,
        size = (512, 512),
        aug_size = (512, 512)
):
    """
    Показывает оригинал и аугментированные пары Image + Mask.
    """
    # 1. Загрузка изображения
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. Загрузка маски
    # Маску читаем в grayscale (0 - фон, 255 - объект)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    # Если маска бинарная, убедимся, что значения 0 и 1 (или 0 и 255)
    # Albumentations лучше работает с масками, где классы обозначены целыми числами

    # 3. Подготовка трансформации
    transform = augmentation_fn(phase='train', size=aug_size)

    # 4. Ресайз оригинала для сравнения
    orig_resized_img = cv2.resize(image_rgb, (size[1], size[0]))
    orig_resized_mask = cv2.resize(mask, (size[1], size[0]))

    # Параметры для денормализации
    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)

    # Создаем фигуру: 2 ряда (верх - картинка, низ - маска)
    # Столбцов: 1 (оригинал) + n_samples (аугментации)
    fig, axes = plt.subplots(2, n_samples + 1, figsize=(4 * (n_samples + 1), 8))

    # === ЛЕВАЯ КОЛОНКА: ОРИГИНАЛ ===
    axes[0, 0].imshow(orig_resized_img)
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')

    axes[1, 0].imshow(orig_resized_mask, cmap='gray')
    axes[1, 0].set_title("Original Mask")
    axes[1, 0].axis('off')

    # === ОСТАЛЬНЫЕ КОЛОНКИ: АУГМЕНТАЦИИ ===
    for i in range(1, n_samples + 1):
        # Применяем аугментацию к паре image + mask
        augmented = transform(image=image_rgb, mask=mask)

        tensor_img = augmented['image']
        tensor_mask = augmented['mask']  # Маска тоже стала тензором (1, H, W) или (H, W)

        # --- Обработка Картинки (Денормализация) ---
        img_np = tensor_img.numpy()
        img_np = img_np * std[:, None, None] + mean[:, None, None]
        img_np = np.clip(img_np, 0, 1)
        img_np = np.transpose(img_np, (1, 2, 0))  # (H, W, C)

        # --- Обработка Маски ---
        # Маска после ToTensorV2 имеет форму (1, H, W) если была 2D, или (H, W)
        # Приводим к 2D numpy для отображения
        if isinstance(tensor_mask, torch.Tensor):
            mask_np = tensor_mask.squeeze().numpy()  # Убираем лишние размерности
        else:
            mask_np = tensor_mask

        # Отрисовка
        axes[0, i].imshow(img_np)
        axes[0, i].set_title(f"Aug Image #{i}")
        axes[0, i].axis('off')

        # Маску рисуем в оттенках серого.
        # Если маска бинарная (0/1), можно наложить цветом для наглядности:
        axes[1, i].imshow(mask_np, cmap='gray')
        axes[1, i].set_title(f"Aug Mask #{i}")
        axes[1, i].axis('off')

        # Опционально: Наложить маску цветом поверх картинки (для проверки совпадения)
        # Создаем цветную маску (зеленую полупрозрачную)
        colored_mask = np.zeros_like(img_np)
        colored_mask[mask_np > 0.5] = [0, 1, 0]  # Зеленый цвет

        axes[0, i].imshow(colored_mask, alpha=0.4)  # Накладываем сверху

    plt.tight_layout()
    plt.show()
