"""Тесты метаданных обучения (run_meta): сборка, автосохранение в fit(),
путь в результате fml.run()."""
import json
from pathlib import Path
from types import SimpleNamespace

import fast_ml_tools as fml
from fast_ml_tools.run_meta import (METADATA_FILENAME, collect_run_metadata,
                                    save_run_metadata)


# ---------------------------------------------------------------------- unit: сборка

def _fake_net():
    epoch_logs = SimpleNamespace(
        best_loss=0.25,
        epochs=[1, 2],
        train_losses=[0.4, 0.25],
        val_losses=[0.3, 0.2],
        metrics=[{"acc": 0.5}, {"acc": 0.7}],
    )
    return SimpleNamespace(
        task="segmentation", model_name="unet", loss_name="dice",
        device="cpu", epochs=2, batch_size=4, image_size=(64, 64),
        train_dataset=[1, 2, 3], val_dataset=None,
        train_logs=SimpleNamespace(epoch_logs=epoch_logs),
    )


def test_collect_run_metadata_from_net():
    """Метаданные собираются из объекта задачи: логи, датасеты, параметры."""
    meta = collect_run_metadata(_fake_net(), duration_sec=12.34)
    assert meta["task"] == "segmentation"
    assert meta["model_name"] == "unet"
    assert meta["best_loss"] == 0.25
    assert meta["final_metrics"] == {"acc": 0.7}
    assert meta["epochs_completed"] == 2
    assert meta["dataset"]["train"] == 3
    assert meta["duration_sec"] == 12.3
    assert "timestamp" in meta and "library_version" in meta
    assert None not in meta.values()  # None-значения отброшены


def test_save_run_metadata_writes_json(tmp_path):
    """save_run_metadata(): файл создаётся рядом, содержимое — валидный JSON."""
    path = tmp_path / "sub" / METADATA_FILENAME
    save_run_metadata(_fake_net(), str(path), extra={"note": "test"})
    assert path.exists()
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert meta["note"] == "test"
    assert meta["best_loss"] == 0.25


# ---------------------------------------------------------------------- e2e: fit()

def test_fit_saves_run_metadata(tmp_path, monkeypatch):
    """fit(): run_metadata.json появляется рядом с весами и содержит итог."""
    import cv2
    import numpy as np
    import torch.nn as nn

    @fml.register_model("v3_meta_unet")
    def v3_meta_unet(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, n, 1))

    data = tmp_path / "data"
    imgs, masks = data / "imgs", data / "masks"
    imgs.mkdir(parents=True)
    masks.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        cv2.imwrite(str(imgs / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(masks / f"img_{i}.png"), mask)

    monkeypatch.chdir(tmp_path)
    result = fml.run(str(data), name="meta_exp", model="v3_meta_unet",
                     loss="dice_bce", image_size=(64, 64), epochs=1,
                     batch_size=2, device_id=-1, num_workers=0, verbose=False)

    # fml.run(): путь к метаданным в результате
    assert result["metadata_path"] is not None
    meta_file = Path(result["metadata_path"])
    assert meta_file.exists()
    assert meta_file.parent == Path(result["model_path"]).parent  # рядом с весами

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta["task"] == "segmentation"
    assert meta["model_name"] == "v3_meta_unet"
    assert meta["best_loss"] < float("inf")
    assert meta["duration_sec"] >= 0
    # без val-папки датасет сплитуется train/val — вместе это все 4 сэмпла
    sizes = meta["dataset"]
    assert (sizes["train"] or 0) + (sizes["val"] or 0) == 4
    assert meta["epochs"] == 1


def test_fit_auto_save_metadata_false(tmp_path, monkeypatch):
    """auto_save_metadata=False: run_metadata.json не создаётся."""
    import cv2
    import numpy as np
    import torch.nn as nn

    @fml.register_model("v3_meta_nometa_unet")
    def v3_meta_nometa_unet(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, n, 1))

    data = tmp_path / "data"
    imgs, masks = data / "imgs", data / "masks"
    imgs.mkdir(parents=True)
    masks.mkdir()
    rng = np.random.default_rng(1)
    for i in range(2):
        img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        cv2.imwrite(str(imgs / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(masks / f"img_{i}.png"), mask)

    monkeypatch.chdir(tmp_path)
    net = fml.train(str(data), model="v3_meta_nometa_unet", loss="dice_bce",
                    image_size=(64, 64), epochs=1, batch_size=2,
                    device_id=-1, num_workers=0, verbose=False)
    net.fit(save_model_path="best.pth", auto_save_metadata=False)

    assert Path(net.model_path).exists()
    assert not (Path(net.model_path).parent / METADATA_FILENAME).exists()