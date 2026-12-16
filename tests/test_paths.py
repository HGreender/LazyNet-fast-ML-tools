"""Тесты нормализации путей: str | Path → Path внутри библиотеки + base_dir.

Публичный API принимает пути как строками, так и pathlib.Path; относительные
пути резолвятся относительно base_dir. Здесь проверяются и сама утилита
resolve_path, и сквозное поведение SegmentationNet / fml.train / fml.predict.
"""
import json

import cv2
import numpy as np
import torch
import torch.nn as nn

import fast_ml_tools as fml
from fast_ml_tools.config import TrainConfig
from fast_ml_tools.paths import resolve_path, resolve_path_list
from fast_ml_tools.tasks.segmentation import SegmentationNet


class TinySegModel(nn.Module):
    """Крошечная сегментационная модель (3 канала -> 1 карта логитов)."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        return self.conv(x)


def _make_tiny_dataset(root, n=4, size=(32, 32)):
    """Создаёт папки imgs/ и masks/ с парами изображение/маска."""
    img_dir = root / "imgs"
    mask_dir = root / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(n):
        img = rng.integers(0, 60, (size[0], size[1], 3), dtype=np.uint8)
        mask = np.zeros(size, dtype=np.uint8)
        mask[5:15, 5:15] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return img_dir, mask_dir


# ---------------------------------------------------------------- resolve_path

class TestResolvePath:
    def test_str_to_path(self):
        from pathlib import Path
        assert resolve_path("models/best.pth") == Path("models/best.pth")

    def test_path_unchanged(self):
        from pathlib import Path
        p = Path("some/dir/model.pth")
        assert resolve_path(p) == p

    def test_none_returns_none(self):
        assert resolve_path(None) is None
        assert resolve_path_list(None) is None

    def test_relative_with_base_dir(self):
        from pathlib import Path
        assert resolve_path("models/best.pth", base_dir="./runs") == Path("runs/models/best.pth")

    def test_absolute_ignores_base_dir(self, tmp_path):
        abs_path = tmp_path / "model.pth"
        assert resolve_path(abs_path, base_dir="/nonexistent") == abs_path
        assert resolve_path(str(abs_path), base_dir="/nonexistent") == abs_path

    def test_list(self):
        from pathlib import Path
        assert resolve_path_list(["a", "b"], base_dir="root") == [Path("root/a"), Path("root/b")]

    def test_base_dir_as_path(self, tmp_path):
        assert resolve_path("sub/model.pth", base_dir=tmp_path) == tmp_path / "sub" / "model.pth"


# -------------------------------------------------------------------- SegmentationNet

class TestSegmentationNetPaths:
    def test_base_dir_resolves_model_path(self, tmp_path):
        # Файл весов создаём заранее — SegmentationNet грузит их в __init__
        weights = tmp_path / "models" / "best_model.pth"
        weights.parent.mkdir(parents=True)
        torch.save(TinySegModel().state_dict(), weights)

        net = SegmentationNet(model=TinySegModel(), model_path="models/best_model.pth",
                      base_dir=tmp_path, verbose=False)
        assert net.base_dir == tmp_path
        assert net.model_path == weights

    def test_str_paths_backward_compatible(self, tmp_path):
        weights = tmp_path / "best.pth"
        torch.save(TinySegModel().state_dict(), weights)
        net = SegmentationNet(model=TinySegModel(), model_path=str(weights), verbose=False)
        assert net.model_path == weights  # str → Path внутри

    def test_train_dirs_resolved(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = SegmentationNet(model=TinySegModel(), loss_name="dice_bce",
                      train_img_dirs=["imgs"], train_mask_dirs=["masks"],
                      base_dir=tmp_path, image_size=(32, 32),
                      device_id=-1, num_workers=0, verbose=False)
        assert net.train_img_dirs == [tmp_path / "imgs"]
        assert net.train_mask_dirs == [tmp_path / "masks"]
        assert net.trainer is not None  # датасеты найдены по относительным путям

    def test_predict_folder_relative_output(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = SegmentationNet(model=TinySegModel(), image_size=(32, 32), base_dir=tmp_path,
                      device_id=-1, num_workers=0, verbose=False)
        net.predict_folder(input_dir="imgs", output_dir="predictions",
                           batch_size=2, num_workers=0,
                           save_overlay=False, save_concat=False)
        assert (tmp_path / "predictions" / "masks").is_dir()
        assert list((tmp_path / "predictions" / "masks").glob("*.png"))

    def test_fit_saves_to_relative_paths(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = SegmentationNet(model=TinySegModel(), loss_name="dice_bce",
                      train_img_dirs=["imgs"], train_mask_dirs=["masks"],
                      base_dir=tmp_path, image_size=(32, 32), epochs=1,
                      batch_size=2, device_id=-1, num_workers=0, verbose=False)
        net.fit(save_model_path="models/best.pth",
                save_logs_path="logs/train.json",
                save_checkpoint_path=None, auto_save_config=False)
        assert (tmp_path / "models" / "best.pth").exists()
        assert (tmp_path / "logs" / "train.json").exists()
        assert net.model_path == tmp_path / "models" / "best.pth"


# ------------------------------------------------------------------ фасад fml

class TestFacadePaths:
    def test_train_with_base_dir(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = fml.train(task="segmentation", model=TinySegModel(), loss="dice_bce",
                        base_dir=tmp_path,
                        train_img_dirs=["imgs"], train_mask_dirs=["masks"],
                        image_size=(32, 32), epochs=1, batch_size=2,
                        device_id=-1, num_workers=0, verbose=False)
        assert net.base_dir == tmp_path
        assert net.train_img_dirs == [tmp_path / "imgs"]

    def test_predict_with_base_dir(self, tmp_path):
        """Ключевой сценарий пользователя: fml.predict без os.path.join."""
        img_dir, _ = _make_tiny_dataset(tmp_path)
        weights = tmp_path / "models" / "best_model.pth"
        weights.parent.mkdir(parents=True)
        torch.save(TinySegModel().state_dict(), weights)

        fml.predict(weights="models/best_model.pth",
                    input_dir="imgs",
                    output_dir="predictions",
                    model=TinySegModel(),
                    base_dir=tmp_path,
                    predict_kwargs={"batch_size": 2, "num_workers": 0,
                                    "save_overlay": False, "save_concat": False})

        assert (tmp_path / "predictions" / "masks").is_dir()
        assert list((tmp_path / "predictions" / "masks").glob("*.png"))
        # входная папка не тронута, выходные артефакты на месте
        assert len(list(img_dir.glob("*.png"))) == 4

    def test_predict_accepts_path_objects(self, tmp_path):
        img_dir, _ = _make_tiny_dataset(tmp_path)
        weights = tmp_path / "best_model.pth"
        torch.save(TinySegModel().state_dict(), weights)

        fml.predict(weights=weights,
                    input_dir=img_dir,
                    output_dir=tmp_path / "out",
                    model=TinySegModel(),
                    predict_kwargs={"batch_size": 2, "num_workers": 0,
                                    "save_overlay": False, "save_concat": False})
        assert (tmp_path / "out" / "masks").is_dir()

    def test_load_with_base_dir(self, tmp_path):
        weights = tmp_path / "w" / "best.pth"
        weights.parent.mkdir(parents=True)
        torch.save(TinySegModel().state_dict(), weights)
        net = fml.load(weights="w/best.pth", model=TinySegModel(),
                       base_dir=tmp_path, device_id=-1, verbose=False)
        assert net.model_path == weights


# ------------------------------------------------------------------- конфиг

class TestConfigPathSerialization:
    def test_path_fields_serializable(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = SegmentationNet(model=TinySegModel(), loss_name="dice_bce",
                      train_img_dirs=["imgs"], train_mask_dirs=["masks"],
                      base_dir=tmp_path, image_size=(32, 32),
                      device_id=-1, num_workers=0, verbose=False)
        cfg = TrainConfig.from_net(net)
        # Path → str: JSON сериализуем без ошибок
        json.dumps(cfg.to_dict())
        assert cfg.params["train_img_dirs"] == [str(tmp_path / "imgs")]

    def test_save_load_roundtrip_with_path(self, tmp_path):
        _make_tiny_dataset(tmp_path)
        net = SegmentationNet(model=TinySegModel(), loss_name="dice_bce",
                      train_img_dirs=["imgs"], train_mask_dirs=["masks"],
                      base_dir=tmp_path, image_size=(32, 32),
                      device_id=-1, num_workers=0, verbose=False)
        cfg_path = tmp_path / "cfg" / "run_config.json"
        TrainConfig.from_net(net).save(cfg_path)  # save принимает Path
        loaded = TrainConfig.load(cfg_path)            # load принимает Path
        assert loaded.params["train_img_dirs"] == [str(tmp_path / "imgs")]
