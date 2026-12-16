"""Тесты единого предиктора инференса SegmentationPredictor."""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from fast_ml_tools.inference import SegmentationPredictor
from fast_ml_tools.ml.augmentations import get_imagenet_encoder_augmentation


class TinySegModel(nn.Module):
    """Крошечная сегментационная модель (1 канал -> 1 карта логитов)."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(x)


@pytest.fixture
def predictor():
    aug = get_imagenet_encoder_augmentation(phase='valid', size=(64, 64))
    model = TinySegModel(in_channels=3)
    return SegmentationPredictor(model=model, device=torch.device('cpu'),
                                 val_augmentation=aug)


def test_predict_array_shape(predictor):
    img = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
    mask, prob, size = predictor.predict_array(img, return_probabilities=True)
    assert mask.shape == (100, 150)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})
    assert prob.shape == (100, 150)
    assert size == (150, 100)  # (Width, Height)


def test_predict_array_threshold_monotonic(predictor):
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask_low = predictor.predict_array(img, threshold=0.1)[0]
    mask_high = predictor.predict_array(img, threshold=0.9)[0]
    # при более высоком пороге маска не может быть "шире"
    assert mask_low.sum() >= mask_high.sum()


def test_predict_path_saves_artifacts(predictor, tmp_path):
    img = np.random.randint(0, 255, (80, 80, 3), dtype=np.uint8)
    img_path = tmp_path / "img.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    mask_path = tmp_path / "mask.png"
    overlay_path = tmp_path / "overlay.png"
    result = predictor.predict_path(
        str(img_path), visualize=False,
        save_mask_path=str(mask_path), save_overlay_path=str(overlay_path))

    assert mask_path.exists()
    assert overlay_path.exists()
    assert result.shape == (80, 80)


def test_predict_folder_writes_outputs(predictor, tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    for i in range(3):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(in_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    out_dir = tmp_path / "out"
    predictor.predict_folder(str(in_dir), output_dir=str(out_dir),
                             batch_size=2, num_workers=0, save_workers=1)

    assert (out_dir / "masks" / "img_0_mask.png").exists()
    assert (out_dir / "overlays" / "img_0_overlay.png").exists()
    assert (out_dir / "concat" / "img_0_viz.png").exists()


def test_draw_contours_returns_image(predictor):
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    prob = np.random.rand(64, 64).astype(np.float32)
    vis = predictor.draw_contours(prob, img, min_threshold=0.5)
    assert vis.shape == (64, 64, 3)


def test_predictor_requires_model():
    with pytest.raises(RuntimeError):
        SegmentationPredictor(model=None, device=torch.device('cpu'),
                              val_augmentation=None)
