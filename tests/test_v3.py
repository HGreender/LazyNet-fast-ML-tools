"""Тесты возможностей V3: Engine v2, контракт FastModel, TaskSpec.defaults,
реестр детекторов форматов, SegmentationConfig, fml.run(), SegmentationNet.
"""
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import fast_ml_tools as fml
from fast_ml_tools.engine import BatchHandler, Engine
from fast_ml_tools.protocol import FastModel
from fast_ml_tools.tasks import TaskSpec

# ---------------------------------------------------------------------- Engine v2

def _loaders(n=8, batch=4):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 1, 8, 8, generator=g)
    y = (x > 0).float()
    ds = TensorDataset(x, y)
    return (DataLoader(ds, batch_size=batch), DataLoader(ds, batch_size=batch))


def _engine(**kwargs):
    train_loader, val_loader = _loaders()
    model = torch.nn.Conv2d(1, 1, kernel_size=3, padding=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    defaults = dict(model=model, train_loader=train_loader, val_loader=val_loader,
                    optimizer=optimizer, loss_fn=torch.nn.BCEWithLogitsLoss(),
                    device="cpu", verbose=False)
    defaults.update(kwargs)
    return Engine(**defaults)


def test_engine_no_val_loader(tmp_path):
    """val_loader=None: эпоха без валидации, best считается по train_loss."""
    engine = _engine(val_loader=None)
    result = engine.fit(epochs=2, save_path=str(tmp_path / "best.pth"))
    assert result["best_loss"] < float("inf")
    assert (tmp_path / "best.pth").exists()


def test_engine_gradient_accumulation(tmp_path):
    """gradient_accumulation_steps: шаг оптимизатора — раз в N батчей."""
    steps = {"n": 0}
    engine = _engine()
    real_step = engine.optimizer.step

    def counting_step(*a, **k):
        steps["n"] += 1
        return real_step(*a, **k)

    engine.optimizer.step = counting_step
    engine.gradient_accumulation_steps = 2
    # 8 сэмплов / batch=4 → 2 батча за эпоху → 1 шаг оптимизатора при accum=2
    engine.fit(epochs=1, save_path=str(tmp_path / "best.pth"))
    assert steps["n"] == 1


def test_engine_per_epoch_scheduler(tmp_path):
    """CosineAnnealingLR шагает по эпохе (step() без аргумента), не падает."""
    engine = _engine()
    engine.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        engine.optimizer, T_max=2)
    result = engine.fit(epochs=2, save_path=str(tmp_path / "best.pth"))
    assert result["best_loss"] < float("inf")


def test_engine_custom_batch_handler_no_targets(tmp_path):
    """BatchHandler без пары «выход/цель» (LLM/VAE): process → (loss, None, None)."""

    class NoTargetsHandler(BatchHandler):
        def process(self, model, batch, device, loss_fn):
            loss = sum(((model(t.to(device)) - 1.0) ** 2).mean() for t in batch)
            return loss, None, None

    model = torch.nn.Linear(4, 4)
    batches = [[torch.randn(4) for _ in range(2)] for _ in range(3)]
    engine = Engine(model=model, train_loader=batches, val_loader=None,
                    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-2),
                    loss_fn=None, device="cpu", verbose=False,
                    batch_handler=NoTargetsHandler())
    result = engine.fit(epochs=2, save_path=str(tmp_path / "best.pth"))
    assert result["best_loss"] < float("inf")


# ---------------------------------------------------------------------- FastModel

def test_fast_model_contract_stubs():
    """FastModel фиксирует fit()/predict(): наследник обязан реализовать."""
    model = FastModel()
    with pytest.raises(NotImplementedError):
        model.fit()
    with pytest.raises(NotImplementedError):
        model.predict("some_dir")


# ---------------------------------------------------------------------- TaskSpec.defaults

def test_task_spec_defaults_merge():
    """defaults задачи применяются; явные overrides приоритетнее."""
    captured = {}

    def builder(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return object()

    fml.register_task("v3_demo_task")(TaskSpec(
        name="v3_demo_task", builder=builder,
        defaults={"epochs": 3, "lr": 0.5}))

    fml.train(task="v3_demo_task")
    assert captured["epochs"] == 3
    assert captured["lr"] == 0.5

    fml.train(task="v3_demo_task", epochs=7)
    assert captured["epochs"] == 7  # override приоритетнее defaults
# ---------------------------------------------------------------------- детекторы форматов

def test_custom_detector_priority(tmp_path):
    """Зарегистрированный детектор с высшим приоритетом побеждает встроенные."""
    from fast_ml_tools.data import (
        DataSpec,
        FormatDetector,
        detect_data,
        register_detector,
    )

    root = tmp_path / "data"
    (root / "imgs").mkdir(parents=True)
    (root / "masks").mkdir()
    (root / "imgs" / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "v3_custom_marker").write_text("")  # маркер: детектор не засоряет другие тесты

    @register_detector(priority=5)
    class _V3CustomDetector(FormatDetector):
        def match(self, r):
            if (r / "v3_custom_marker").exists():
                return DataSpec(task="v3_custom", format="v3_custom", params={"ok": True})
            return None

    spec = detect_data(root)
    assert spec.task == "v3_custom"
    assert spec.params == {"ok": True}


# ---------------------------------------------------------------------- SegmentationConfig

def test_segmentation_config_is_schema_source():
    """_CONFIG_FIELDS выводится из SegmentationConfig (единственный источник)."""
    from dataclasses import fields

    from fast_ml_tools import SegmentationConfig
    from fast_ml_tools.config import _CONFIG_FIELDS

    assert _CONFIG_FIELDS == tuple(f.name for f in fields(SegmentationConfig))
    assert "tile_stitch_mode" in _CONFIG_FIELDS
    assert "epochs" in _CONFIG_FIELDS


def test_segmentation_net_alias():
    """LazyNet/SegmentationNet и LazyNetOptuna/SegmentationOptuna — те же классы."""
    assert fml.LazyNet is fml.SegmentationNet
    assert fml.LazyNetOptuna is fml.SegmentationOptuna


def test_legacy_lazy_shims():
    """fast_ml_tools.lazy.* — shim'и: реэкспортируют классы из tasks/segmentation."""
    import fast_ml_tools.lazy.augmentations as legacy_aug
    import fast_ml_tools.lazy.inference_api as legacy_inf
    import fast_ml_tools.lazy.lazy as legacy_lazy
    import fast_ml_tools.lazy.lazy_optuna as legacy_opt
    import fast_ml_tools.lazy.onnx as legacy_onnx
    from fast_ml_tools.tasks.segmentation import augmentations, inference, net, onnx, optuna

    assert legacy_lazy.SegmentationNet is net.SegmentationNet
    assert legacy_lazy.LazyNet is net.LazyNet
    assert legacy_lazy.InferenceMixin is inference.InferenceMixin
    assert legacy_lazy.OnnxExportMixin is onnx.OnnxExportMixin
    assert legacy_lazy.resolve_augmentation is augmentations.resolve_augmentation
    assert legacy_lazy.identity_collate is augmentations.identity_collate
    assert legacy_aug.build_augmentations is augmentations.build_augmentations
    assert legacy_inf.InferenceMixin is inference.InferenceMixin
    assert legacy_onnx.OnnxExportMixin is onnx.OnnxExportMixin
    assert legacy_opt.SegmentationOptuna is optuna.SegmentationOptuna
    assert legacy_opt.LazyNetOptuna is optuna.LazyNetOptuna


# ---------------------------------------------------------------------- fml.run()

def test_fml_run_e2e(tmp_path, monkeypatch):
    """fml.run(): train → fit → predict одной строкой; артефакты в runs/<name>/."""
    import cv2
    import numpy as np
    import torch.nn as nn

    @fml.register_model("v3_run_unet")
    def v3_run_unet(classes, activation=None):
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
    result = fml.run(str(data), name="exp1", test_dir=str(imgs),
                     model="v3_run_unet", loss="dice_bce",
                     image_size=(64, 64), epochs=1, batch_size=2,
                     device_id=-1, num_workers=0, verbose=False)

    assert Path(result["model_path"]).exists()
    assert "runs" in str(result["model_path"])  # артефакты собраны в runs/exp1/
    assert Path(result["config_path"]).exists()  # run_config.json рядом с весами
    assert "predictions" in result  # инференс test_dir выполнен


def test_cli_run_parser():
    """CLI: субкоманда run с --name/--test-dir парсится."""
    from fast_ml_tools.cli import build_parser

    args = build_parser().parse_args(
        ["run", "data/", "--name", "exp", "--test-dir", "test/", "--epochs", "2"])
    assert args.command == "run"
    assert args.name == "exp"
    assert args.test_dir == "test/"
    assert args.epochs == 2
