"""Тесты единого контракта FastModel (protocol.py) и сериализации конфигов."""
import json

import cv2
import numpy as np
import pytest
import torch.nn as nn

import fast_ml_tools as fml
from fast_ml_tools.config import TrainConfig
from fast_ml_tools.protocol import FastModel


@pytest.fixture
def seg_dirs(tmp_path):
    """Синтетическая пара изображение+маска для SegmentationNet."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return img_dir, mask_dir


@pytest.fixture
def class_dirs(tmp_path):
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    for cls in ("cats", "dogs"):
        (root / cls).mkdir(parents=True)
        for i in range(2):
            img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(root / cls / f"{cls}_{i}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return root


def test_segmentation_net_implements_fast_model(seg_dirs):
    img_dir, mask_dir = seg_dirs

    @fml.register_model("proto_protocol_conv")
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    net = fml.SegmentationNet(model_name="proto_protocol_conv", loss_name="dice_bce",
                      train_img_dirs=[str(img_dir)], train_mask_dirs=[str(mask_dir)],
                      image_size=(32, 32), device_id=-1, num_workers=0, verbose=False)

    assert isinstance(net, FastModel)
    assert net.task == "segmentation"
    assert hasattr(net, "predict")  # единый контракт: predict = predict_folder
    assert callable(net.predict)


def test_classification_implements_fast_model(class_dirs):
    net = fml.ClassificationNet(model_name="mobilenet_v3_small",
                                train_dir=str(class_dirs), image_size=(32, 32),
                                epochs=1, batch_size=2, device_id=-1,
                                num_workers=0, verbose=False)

    assert isinstance(net, FastModel)
    assert net.task == "classification"
    assert hasattr(net, "predict")


def test_config_serialization_roundtrip(seg_dirs, tmp_path):
    """config → save_config → load: params JSON-совместимы и полны."""
    img_dir, mask_dir = seg_dirs

    @fml.register_model("proto_cfg_conv")
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    net = fml.SegmentationNet(model_name="proto_cfg_conv", loss_name="dice_bce",
                      train_img_dirs=[str(img_dir)], train_mask_dirs=[str(mask_dir)],
                      image_size=(32, 32), device_id=-1, num_workers=0, verbose=False)

    cfg = net.config
    assert isinstance(cfg, TrainConfig)
    assert cfg.task == "segmentation"
    assert cfg.params["model_name"] == "proto_cfg_conv"

    path = net.save_config(str(tmp_path / "run_config.json"))
    loaded = TrainConfig.load(str(path))
    assert loaded.params["model_name"] == "proto_cfg_conv"
    # Path → str, tuple → list: файл валидный и переносимый
    with open(path, encoding="utf-8") as f:
        json.load(f)


def test_classification_config_serialization(class_dirs, tmp_path):
    """Классификация теперь тоже сериализует запуск (раньше не умела)."""
    net = fml.ClassificationNet(model_name="mobilenet_v3_small",
                                train_dir=str(class_dirs), image_size=(32, 32),
                                epochs=3, batch_size=2, device_id=-1,
                                num_workers=0, verbose=False)

    path = net.save_config(str(tmp_path / "clf_config.json"))
    loaded = TrainConfig.load(str(path))
    assert loaded.task == "classification"
    assert loaded.params["model_name"] == "mobilenet_v3_small"
    assert loaded.params["epochs"] == 3
    assert loaded.params["image_size"] == [32, 32]


def test_train_config_from_params_jsonable():
    """from_params сериализует Path/tuple в JSON-совместимые значения."""
    from pathlib import Path
    cfg = TrainConfig.from_params("classification",
                                  {"image_size": (64, 64), "dir": Path("/tmp/x")})
    assert cfg.params["image_size"] == [64, 64]
    assert cfg.params["dir"] == "/tmp/x"
