"""Тайлинг для инференса и обучения по тайлам.

Нативный масштаб без ресайза: сетка перекрывающихся тайлов, вырезка
с дополнением краёв и склейка карт вероятностей (mean/max).
"""
import cv2
import numpy as np
import torch

from .model_channels import get_model_in_channels


def resolve_stride(tile_size: int, stride: int | float | None) -> int:
    """
    Приводит tile_stride к пикселям.

    None -> 3/4 от tile_size (перекрытие 25%);
    float в (0, 1] -> доля от tile_size (например, 0.75 = перекрытие 25%);
    int или float больше 1 -> пиксели.
    """
    if stride is None:
        return max(1, tile_size * 3 // 4)
    if isinstance(stride, float) and 0.0 < stride <= 1.0:
        return max(1, int(tile_size * stride))
    return int(stride)


def compute_tile_starts(image_size: tuple[int, int],
                        tile_size: int,
                        stride: int | float | None = None) -> list[tuple[int, int]]:
    """
    Координаты верхних левых углов тайлов (y0, x0) с перекрытием.

    Тайлы режутся в нативном масштабе без ресайза. Последний старт
    прижимается к краю, чтобы каждый пиксель был покрыт хотя бы одним тайлом.
    Если размер меньше tile_size, возвращается единственный старт 0
    (тайл дополняется вызывающей стороной).

    Args:
        image_size: (H, W) изображения.
        tile_size: сторона тайла.
        stride: шаг между стартами тайлов: пиксели или доля в (0, 1]
            от tile_size (см. resolve_stride); None -> 3/4 от tile_size.

    Returns:
        Список кортежей (y0, x0).
    """
    h, w = image_size
    if tile_size <= 0:
        raise ValueError(f"tile_size должен быть положительным, получен {tile_size}")
    stride = resolve_stride(tile_size, stride)
    if stride <= 0 or stride > tile_size:
        raise ValueError(f"stride должен быть в (0, tile_size], получен {stride} при tile_size={tile_size}")

    def _starts(dim: int) -> list[int]:
        if dim <= tile_size:
            return [0]
        starts = list(range(0, dim - tile_size + 1, stride))
        if starts[-1] != dim - tile_size:
            starts.append(dim - tile_size)
        return starts

    return [(y, x) for y in _starts(h) for x in _starts(w)]


def crop_tile_padded(array: np.ndarray, y0: int, x0: int, tile_size: int, pad_value: int = 0) -> np.ndarray:
    """
    Вырезает окно tile_size x tile_size из массива (H, W) или (H, W, C).
    Если окно выходит за границы массива, оно дополняется pad_value.
    """
    h, w = array.shape[:2]
    if array.ndim == 3:
        canvas = np.full((tile_size, tile_size, array.shape[2]), pad_value, dtype=array.dtype)
    else:
        canvas = np.full((tile_size, tile_size), pad_value, dtype=array.dtype)
    y1, x1 = min(y0 + tile_size, h), min(x0 + tile_size, w)
    canvas[:y1 - y0, :x1 - x0] = array[y0:y1, x0:x1]
    return canvas


def split_into_tiles(image: np.ndarray,
                     tile_size: int,
                     stride: int | float | None = None,
                     pad_value: int = 0) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """
    Режет изображение (H, W, C) или (H, W) на тайлы tile_size x tile_size в нативном масштабе.

    Args:
        pad_value: значение заполнения тайлов у краёв изображения
            (0 — чёрный, 255 — белый, например, для фона манги).

    Returns:
        (tiles, coords): список тайлов и их координаты (y0, x0).
    """
    if image.ndim not in (2, 3):
        raise ValueError(f"image должен быть (H, W) или (H, W, C), получен shape {image.shape}")
    coords = compute_tile_starts(image.shape[:2], tile_size, stride)
    tiles = [crop_tile_padded(image, y0, x0, tile_size, pad_value) for (y0, x0) in coords]
    return tiles, coords


def stitch_tiles(tile_probs, coords, output_shape: tuple[int, int], tile_size: int,
                 mode: str = "mean") -> np.ndarray:
    """
    Склеивает карты вероятностей тайлов в одну карту output_shape (H, W).
    В зонах перекрытия значения объединяются согласно mode:
        - "mean": усреднение (дефолт);
        - "max":  максимум (убирает обрезки на швах тайлов за счёт
          более агрессивного объединения, ценой возможных ложных срабатываний).

    Args:
        tile_probs: итерируемый набор карт (tile_size, tile_size).
        coords: координаты тайлов (y0, x0).
        output_shape: (H, W) результата (оригинальный размер изображения).
        tile_size: сторона тайла.
        mode: способ объединения в зонах перекрытия: "mean" или "max".

    Returns:
        float32 карта (H, W).
    """
    if mode not in ("mean", "max"):
        raise ValueError(f"mode должен быть 'mean' или 'max', получен {mode}")
    h, w = output_shape
    acc = np.zeros((h, w), dtype=np.float64)
    cnt = np.zeros((h, w), dtype=np.float64)
    for prob, (y0, x0) in zip(tile_probs, coords, strict=False):
        y1, x1 = min(y0 + tile_size, h), min(x0 + tile_size, w)
        sub = prob[:y1 - y0, :x1 - x0]
        if mode == "mean":
            acc[y0:y1, x0:x1] += sub
            cnt[y0:y1, x0:x1] += 1.0
        else:  # max
            np.maximum(acc[y0:y1, x0:x1], sub, out=acc[y0:y1, x0:x1])
    if mode == "mean":
        return (acc / np.maximum(cnt, 1.0)).astype(np.float32)
    return acc.astype(np.float32)


def tiled_predict_probs(
        model,
        image: np.ndarray,
        tile_size: int = 512,
        stride: int | float | None = None,
        device=None,
        batch_size: int = 8,
        class_idx: int = 0,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        pad_value: int = 0,
        stitch_mode: str = "mean"
) -> np.ndarray:
    """
    Карта вероятностей в нативном разрешении изображения по перекрывающимся тайлам.

    Изображение не ресайзится и не растягивается: тайлы режутся в нативном
    масштабе, прогоняются через модель батчами и склеиваются в зонах
    перекрытия согласно stitch_mode.

    Args:
        model: torch-модель в режиме eval, выход (B, C, H, W).
        image: uint8 RGB (H, W, 3), (H, W, 1) или gray (H, W).
        tile_size: сторона тайла.
        stride: шаг между тайлами: пиксели или доля в (0, 1] от tile_size;
            None -> 3/4 от tile_size (перекрытие 25%).
        device: устройство для тензора.
        batch_size: число тайлов на один forward.
        class_idx: индекс класса для многоканального выхода.
        mean/std: нормализация по каналам (как A.Normalize в аугментации обучения);
            None -> без нормализации (вход [0, 1]).
        pad_value: значение заполнения тайлов у краёв изображения
            (0 — чёрный, 255 — белый, например, для фона манги).
        stitch_mode: способ объединения в зонах перекрытия: "mean" (усреднение)
            или "max" (максимум — убирает обрезки на швах тайлов).

    Returns:
        Карта вероятностей (H, W) float32 в [0, 1] в нативном масштабе.
    """
    if stitch_mode not in ("mean", "max"):
        raise ValueError(f"stitch_mode должен быть 'mean' или 'max', получен {stitch_mode}")
    if image is None or image.ndim not in (2, 3):
        raise ValueError(f"image должен быть (H, W) или (H, W, C), получен {image.shape}")

    if image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]

    in_channels = get_model_in_channels(model)
    if in_channels is None:
        in_channels = 1 if image.ndim == 2 else 3
    if in_channels == 1 and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif in_channels == 3 and image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    tiles, coords = split_into_tiles(image, tile_size, stride, pad_value=pad_value)

    was_training = model.training
    model.eval()
    if mean is not None and std is None:
        raise ValueError("std должен быть задан вместе с mean")
    tile_probs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tiles), batch_size):
            batch_tiles = tiles[i:i + batch_size]
            batch_np = np.stack([t.astype(np.float32) / 255.0 for t in batch_tiles])
            if batch_np.ndim == 3:
                batch = torch.from_numpy(batch_np[:, None, :, :])
            else:
                batch = torch.from_numpy(batch_np).permute(0, 3, 1, 2)
            if mean is not None and std is not None:
                if len(mean) != batch.shape[1] or len(std) != batch.shape[1]:
                    raise ValueError(
                        f"mean/std должны быть по числу каналов модели ({batch.shape[1]}), "
                        f"получено mean={mean}, std={std}")
                mean_t = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
                std_t = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
                batch = (batch - mean_t) / std_t
            if device is not None:
                batch = batch.to(device)
            output = model(batch)
            if output.shape[1] == 1:
                probs = torch.sigmoid(output).squeeze(1)
            else:
                probs = torch.softmax(output, dim=1)[:, class_idx, :, :]
            tile_probs.extend(probs.cpu().numpy())
    if was_training:
        model.train()

    return stitch_tiles(tile_probs, coords, image.shape[:2], tile_size, mode=stitch_mode)
