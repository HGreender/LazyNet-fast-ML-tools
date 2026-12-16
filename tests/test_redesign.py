"""Тесты переработанного ядра: магический predict, декларативные модели,
ранняя валидация task↔model, callbacks Engine, новый контракт factory(ctx), CLI.
"""
import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import fast_ml_tools as fml
from fast_ml_tools.engine import Callback, Engine
from fast_ml_tools.registry import MODEL_REGISTRY, ModelContext


def _make_seg_dataset(root, n=4, size=(32, 32)):
    img_dir = root / "imgs"
    mask_dir = root / "masks"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    for i in range(n):
        img = rng.integers(0, 60, (*size, 3), dtype=np.uint8)
        mask = np.zeros(size, dtype=np.uint8)
        mask[5:15, 5:15] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return img_dir, mask_dir


# ---------------------------------------------------------------------------
# Магический predict: задача восстанавливается из run_config.json
# ---------------------------------------------------------------------------

def test_magic_predict_restores_task_from_config(tmp_path):
    """fml.predict без task/model — по run_config.json рядом с весами."""

    @fml.register_model("redesign_magic_conv", task="segmentation")
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    img_dir, mask_dir = _make_seg_dataset(tmp_path / "data")
    net = fml.train(task="segmentation", model="redesign_magic_conv", loss="dice_bce",
                    train_img_dirs=[str(img_dir)], train_mask_dirs=[str(mask_dir)],
                    image_size=(32, 32), epochs=1, batch_size=2,
                    device_id=-1, num_workers=0, verbose=False)

    run_dir = tmp_path / "run"
    weights = run_dir / "best.pth"
    net.fit(save_model_path=str(weights),
            save_logs_path=str(run_dir / "logs.json"),
            auto_save_config=True)
    assert (run_dir / "run_config.json").exists()

    new_input = tmp_path / "new_images"
    new_input.mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        img = rng.integers(0, 60, (32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(new_input / f"n_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    out_dir = tmp_path / "out"
    fml.predict(weights=str(weights), input_dir=str(new_input), output_dir=str(out_dir),
                predict_kwargs={"batch_size": 2, "num_workers": 0,
                                "save_overlay": False, "save_concat": False})
    assert (out_dir / "masks").is_dir()
    assert list((out_dir / "masks").glob("*.png"))


# ---------------------------------------------------------------------------
# Ранняя валидация task <-> model
# ---------------------------------------------------------------------------

def test_model_task_mismatch_raises_early():
    """Модель классификации + задача сегментации -> ошибка до обучения."""
    with pytest.raises(ValueError, match="предназначена для задачи"):
        fml.train(task="segmentation", model="resnet18")


# ---------------------------------------------------------------------------
# Декларативные модели, метаданные, info, новый контракт factory(ctx)
# ---------------------------------------------------------------------------

def test_info_returns_metadata():
    info = fml.info("efficientnetb4_unet")
    assert info["task"] == "segmentation"
    assert info["in_channels"] == 3
    assert info["pretrained"] == "imagenet"
    assert "efficientnetb4_unet" in info["factory"]


def test_declarative_string_factory_resolves():
    """Строковая фабрика 'module:attr' резолвится лениво и создаёт объект."""
    loss_fn = fml.LOSS_REGISTRY.create("cross_entropy")
    assert isinstance(loss_fn, nn.CrossEntropyLoss)


def test_factory_ctx_contract():
    """Новый контракт factory(ctx): контекст доходит до фабрики."""

    @fml.register_model("redesign_ctx_model", task="segmentation", in_channels=3)
    def ctx_factory(ctx: ModelContext):
        return nn.Conv2d(ctx.in_channels or 3, ctx.n_classes, kernel_size=1)

    model = MODEL_REGISTRY.create("redesign_ctx_model",
                                  ctx=ModelContext(n_classes=2, in_channels=3))
    assert isinstance(model, nn.Conv2d)
    assert model.in_channels == 3
    assert model.out_channels == 2


# ---------------------------------------------------------------------------
# Классификация: лосс через реестр (честность)
# ---------------------------------------------------------------------------

def test_classification_uses_registry_loss(tmp_path):
    """loss_name доходит до модели и резолвится через реестр."""
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    for cls in ("a", "b"):
        (root / cls).mkdir(parents=True)
        for i in range(2):
            img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(root / cls / f"{cls}_{i}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    net = fml.ClassificationNet(model_name="mobilenet_v3_small", loss_name="cross_entropy",
                                train_dir=str(root), image_size=(32, 32), epochs=1,
                                batch_size=2, device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net.loss_fn, nn.CrossEntropyLoss)
    assert net.loss_name == "cross_entropy"


# ---------------------------------------------------------------------------
# Engine: пользовательские callbacks
# ---------------------------------------------------------------------------

def _synthetic_engine(**kwargs):
    from torch.utils.data import DataLoader, TensorDataset
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 1, 8, 8, generator=g)
    y = (x > 0).float()
    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=4)
    model = nn.Conv2d(1, 1, 3, padding=1)
    defaults = dict(model=model, train_loader=loader, val_loader=loader,
                    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
                    loss_fn=nn.BCEWithLogitsLoss(), device="cpu", verbose=False)
    defaults.update(kwargs)
    return Engine(**defaults)


def test_engine_custom_callback_receives_epochs(tmp_path):
    """Пользовательский callback получает on_epoch_end с логами каждой эпохи."""
    seen = []

    class Recorder(Callback):
        def on_epoch_end(self, engine, logs):
            seen.append(logs["epoch"])

    engine = _synthetic_engine(callbacks=[Recorder()])
    engine.fit(epochs=2, save_path=str(tmp_path / "best.pth"))
    assert seen == [0, 1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_list_runs(capsys):
    from fast_ml_tools.cli import main
    code = main(["list", "model", "--task", "classification"])
    out = capsys.readouterr().out
    assert code == 0
    assert "resnet18" in out


def test_cli_info_runs(capsys):
    from fast_ml_tools.cli import main
    code = main(["info", "efficientnetb4_unet"])
    out = capsys.readouterr().out
    assert code == 0
    assert "segmentation" in out
