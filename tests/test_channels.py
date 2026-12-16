"""Тесты согласованности каналов модели и пайплайна аугментаций.

Регрессия на баг: 1-канальные модели (efficientnet*_unet_1ch) не обучались
«из коробки» — датасет отдаёт RGB, дефолтная аугментация 3-канальная, а stem
такой модели ждёт 1 канал. SegmentationNet теперь сам определяет каналы модели
(get_model_in_channels) и переключается на grayscale-пайплайн; несовпадение
каналов даёт понятную ValueError.
"""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import fast_ml_tools as fml
from fast_ml_tools.ml.augmentations import get_grayscale_imagenet_augmentation
from fast_ml_tools.ml.utils import get_model_in_channels


class Tiny1chModel(nn.Module):
    """Крошечная 1-канальная сегментационная модель (без smp-шаблона — проверяет fallback)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 1, kernel_size=1)

    def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))


def _make_data(tmp_path, n=4, size=(64, 64)):
    """Пара RGB-изображений с масками (половина — негативы, половина —позитивы)."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(42)
    for i in range(n):
        img = rng.integers(0, 60, (*size, 3), dtype=np.uint8)
        mask = np.zeros(size, dtype=np.uint8)
        if i % 2 == 0:
            mask[10:-10, 10:-10] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return str(img_dir), str(mask_dir)


def _train_kwargs(img_dir, mask_dir):
    return dict(
        task="segmentation",
        loss="dice_bce",
        train_img_dirs=[img_dir],
        train_mask_dirs=[mask_dir],
        mask_suffix="_mask",
        image_size=(64, 64),
        epochs=1,
        batch_size=2,
        train_ratio=0.75,
        stratify_by_mask=False,
        device_id=-1,
        num_workers=0,
        verbose=False,
    )


def test_get_model_in_channels():
    """Определение каналов: None, первый Conv2d, smp-шаблон."""
    assert get_model_in_channels(None) is None
    assert get_model_in_channels(nn.Identity()) is None
    assert get_model_in_channels(Tiny1chModel()) == 1
    assert get_model_in_channels(nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))) == 3


def test_grayscale_augmentation_from_rgb():
    """Grayscale-пайплайн включает ToGray: RGB-вход -> 1-канальный тензор."""
    aug = get_grayscale_imagenet_augmentation(phase='valid', size=(64, 64))
    out = aug(image=np.zeros((100, 120, 3), dtype=np.uint8))['image']
    assert isinstance(out, torch.Tensor)
    assert out.shape[0] == 1


def test_segmentation_net_1ch_smp_model_trains(tmp_path):
    """efficientnetb4_unet_1ch на RGB-данных: авто-grayscale, обучение, инференс."""
    img_dir, mask_dir = _make_data(tmp_path)
    net = fml.train(model="efficientnetb4_unet_1ch", **_train_kwargs(img_dir, mask_dir))

    image, _ = net.train_dataset[0]
    assert image.shape[0] == 1  # датасет отдаёт 1-канальные сэмплы

    net.fit(save_model_path=str(tmp_path / "best_model.pth"),
            save_logs_path=str(tmp_path / "logs.json"))

    img = np.random.default_rng(0).integers(0, 60, (64, 64, 3), dtype=np.uint8)
    mask = net.predict_image(img, threshold=0.5)
    assert mask.shape == (64, 64)


def test_segmentation_net_1ch_custom_model_trains(tmp_path):
    """Кастомная 1-канальная nn.Module через fml.train тоже получает grayscale."""
    img_dir, mask_dir = _make_data(tmp_path)
    net = fml.train(model=Tiny1chModel(), **_train_kwargs(img_dir, mask_dir))

    image, _ = net.train_dataset[0]
    assert image.shape[0] == 1

    net.fit(save_model_path=str(tmp_path / "best_model.pth"),
            save_logs_path=str(tmp_path / "logs.json"))


def test_channel_mismatch_clear_error(tmp_path):
    """3-канальная модель + grayscale-аугментация -> понятная ValueError при создании."""
    img_dir, mask_dir = _make_data(tmp_path)
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1),
                          nn.Conv2d(8, 1, kernel_size=1))
    with pytest.raises(ValueError, match="канал"):
        fml.train(model=model,
                  augmentation_fn=get_grayscale_imagenet_augmentation,
                  **_train_kwargs(img_dir, mask_dir))
