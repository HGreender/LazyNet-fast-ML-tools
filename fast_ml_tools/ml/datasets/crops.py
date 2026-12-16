"""Генерация тайлов и кропов для обучения сегментации по тайлам.

Вынесено из ``multi_dirs.py``: сетка перекрывающихся тайлов ('grid'),
случайные кропы target size с поз-aware центрированием ('random')
и приведение пары «изображение/маска» к тензорам.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from fast_ml_tools.ml.utils.tiling import (
    compute_tile_starts,
    resolve_stride,
)

__all__ = [
    "build_random_crops",
    "build_tile_samples",
    "mask_boxes",
    "prepare_sample",
]


def _image_size(path: str) -> tuple[int, int]:
    """Возвращает размер изображения (H, W), читая его с диска."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return int(img.shape[0]), int(img.shape[1])


def build_tile_samples(samples, tile_size, tile_stride):
    """
    Раскрывает пары (img_path, mask_path) в список (img_path, mask_path, y0, x0)
    с перекрывающимися тайлами, режущимися в нативном масштабе.

    Returns:
        (tile_samples, tile_counts): tile_counts - число тайлов на каждую пару.
    """
    if not tile_size:
        return [(img_path, mask_path, 0, 0) for img_path, mask_path in samples], [1] * len(samples)

    tile_stride = resolve_stride(tile_size, tile_stride)
    tile_samples = []
    tile_counts = []
    for img_path, mask_path in samples:
        h, w = _image_size(img_path)
        starts = compute_tile_starts((h, w), tile_size, tile_stride)
        tile_samples.extend((img_path, mask_path, y0, x0) for (y0, x0) in starts)
        tile_counts.append(len(starts))
    return tile_samples, tile_counts


def mask_boxes(mask_bin: np.ndarray, min_pixels_threshold: int) -> list[tuple[int, int]]:
    """Центры (cy, cx) связных компонент бинарной маски с площадью >= min_pixels_threshold."""
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, num):
        left, top, bw, bh, area = stats[i]
        if area >= min_pixels_threshold:
            boxes.append((top + bh // 2, left + bw // 2))
    return boxes


def build_random_crops(samples, tile_size, crops_per_page, seed, epoch,
                       min_pixels_threshold, positive_crop_prob):
    """
    Генерирует случайные кропы target size в нативном масштабе на одну эпоху.

    С вероятностью positive_crop_prob центр кропа берётся из GT-бабла (с джиттером
    +-tile_size/4), чтобы кроп гарантированно содержал бабл; иначе центр равномерный
    по странице. Кропы могут выходить за края страницы (в __getitem__ дополняются нулями).

    Returns:
        (crops, crop_positive): crops - список (img_path, mask_path, y0, x0);
        crop_positive - список bool: содержит ли кроп хотя бы min_pixels_threshold
        positive-пикселей.
    """
    rng = np.random.default_rng(seed + epoch)
    crops = []
    crop_positive = []
    for img_path, mask_path in samples:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        h, w = mask.shape[:2]
        mask_bin = mask > 127
        boxes = mask_boxes(mask_bin, min_pixels_threshold)
        for _ in range(crops_per_page):
            if boxes and rng.random() < positive_crop_prob:
                cy, cx = boxes[int(rng.integers(len(boxes)))]
                jitter = tile_size // 4
                jitter_y = int(rng.integers(-jitter, jitter + 1))
                jitter_x = int(rng.integers(-jitter, jitter + 1))
                y0 = int(np.clip(cy - tile_size // 2 + jitter_y, 0, max(0, h - 1)))
                x0 = int(np.clip(cx - tile_size // 2 + jitter_x, 0, max(0, w - 1)))
            else:
                y0 = int(rng.integers(0, max(1, h)))
                x0 = int(rng.integers(0, max(1, w)))
            y1, x1 = min(y0 + tile_size, h), min(x0 + tile_size, w)
            crops.append((img_path, mask_path, y0, x0))
            crop_positive.append(int(mask_bin[y0:y1, x0:x1].sum()) >= min_pixels_threshold)
    return crops, crop_positive


def prepare_sample(image, mask, augmentation):
    """Аугментация (если задана) и приведение к тензорам: image (C,H,W) float [0,1], mask (1,H,W)."""
    if augmentation:
        augmented = augmentation(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

    if isinstance(image, np.ndarray):
        # HWC -> CHW и нормализация к [0, 1]
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
    elif isinstance(image, torch.Tensor):
        # Если аугментация вернула tensor, убедимся что он float
        if image.dtype == torch.uint8:
            image = image.float() / 255.0

    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)

    # Убедимся, что у маски есть размерность канала (1, H, W)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    return image, mask
