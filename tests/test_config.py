"""Тесты сериализуемого конфига TrainConfig и воспроизводимости запуска."""
import pytest

from fast_ml_tools.config import TrainConfig
from fast_ml_tools.tasks.segmentation import SegmentationNet


@pytest.fixture
def tiny_net():
    """SegmentationNet без данных (только модель) — для проверки снимка параметров."""
    return SegmentationNet(model_name='efficientnetb4_unet_1ch',
                   train_img_dirs=None, train_mask_dirs=None)


def test_config_roundtrip(tmp_path, tiny_net):
    cfg = TrainConfig.from_net(tiny_net)
    path = tmp_path / "config.json"
    cfg.save(str(path))

    loaded = TrainConfig.load(str(path))
    assert loaded.task == cfg.task
    assert loaded.params["model_name"] == "efficientnetb4_unet_1ch"
    assert loaded.params["epochs"] == tiny_net.epochs
    # image_size сериализуется как list и восстанавливается как tuple в build()
    assert isinstance(loaded.params["image_size"], list)


def test_config_contains_key_params(tmp_path, tiny_net):
    cfg = TrainConfig.from_net(tiny_net)
    d = cfg.to_dict()
    for key in ("model_name", "loss_name", "epochs", "batch_size", "lr", "image_size"):
        assert key in d["params"] or key == "loss_name"  # loss_name может быть None


def test_config_save_creates_dir(tmp_path, tiny_net):
    cfg = TrainConfig.from_net(tiny_net)
    path = tmp_path / "nested" / "dir" / "config.json"
    cfg.save(str(path))
    assert path.exists()


def test_segmentation_net_save_config(tmp_path, tiny_net):
    path = tiny_net.save_config(str(tmp_path / "run_config.json"))
    loaded = TrainConfig.load(path)
    assert loaded.params["model_name"] == "efficientnetb4_unet_1ch"


def test_from_config_builds_net(tmp_path):
    """fml.from_config восстанавливает SegmentationNet из сохранённого конфига."""
    import fast_ml_tools as fml

    cfg = TrainConfig(
        task="segmentation",
        params={
            "model_name": "efficientnetb4_unet_1ch",
            "loss_name": "dice_bce",
            "image_size": [64, 64],
            "epochs": 1,
            "batch_size": 1,
        },
    )
    path = tmp_path / "cfg.json"
    cfg.save(str(path))

    net = fml.from_config(str(path))
    assert isinstance(net, SegmentationNet)
    assert net.model_name == "efficientnetb4_unet_1ch"


def test_train_with_config_object():
    """fml.train(config=TrainConfig(...)) использует параметры конфига как дефолты."""
    import fast_ml_tools as fml

    cfg = TrainConfig(
        task="segmentation",
        params={
            "model_name": "efficientnetb4_unet_1ch",
            "loss_name": "dice_bce",
            "image_size": [64, 64],
            "epochs": 3,
        },
    )
    net = fml.train(config=cfg)
    assert isinstance(net, SegmentationNet)
    assert net.model_name == "efficientnetb4_unet_1ch"
    assert net.loss_name == "dice_bce"
    assert net.epochs == 3
    # image_size из конфига (list) конвертируется в tuple
    assert net.image_size == (64, 64)


def test_train_config_overridden_by_explicit_args():
    """Явные аргументы имеют приоритет над параметрами конфига."""
    import fast_ml_tools as fml

    cfg = TrainConfig(
        task="segmentation",
        params={"model_name": "efficientnetb4_unet_1ch", "loss_name": "dice_bce", "epochs": 3},
    )
    net = fml.train(config=cfg, epochs=7)
    assert net.epochs == 7          # override приоритетнее конфига
    assert net.model_name == "efficientnetb4_unet_1ch"  # из конфига


def test_fit_auto_saves_config(tmp_path):
    """fit(auto_save_config=True) пишет run_config.json рядом с весами."""
    import cv2
    import numpy as np
    import torch.nn as nn

    import fast_ml_tools as fml

    @fml.register_model("cfg_test_unet")
    def cfg_test_unet(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, n, 1))

    # синтетический датасет: 4 пары изображение+маска 64x64
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255  # квадрат в центре — гарантированный positive
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)

    net = fml.train(task="segmentation", model="cfg_test_unet", loss="dice_bce",
                    train_img_dirs=[str(img_dir)], train_mask_dirs=[str(mask_dir)],
                    image_size=(64, 64), epochs=1, batch_size=2, device_id=-1,
                    num_workers=0, verbose=False)

    model_path = tmp_path / "models" / "best.pth"
    net.fit(save_model_path=str(model_path),
            save_logs_path=str(tmp_path / "logs.json"),
            auto_save_config=True)

    assert model_path.exists()
    config_path = tmp_path / "models" / "run_config.json"
    assert config_path.exists(), "fit() должен автосохранять run_config.json"
    loaded = TrainConfig.load(str(config_path))
    assert loaded.params["model_name"] == "cfg_test_unet"
