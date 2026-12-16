"""Тесты генерик-движка обучения (fast_ml_tools.engine.Engine)."""
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fast_ml_tools.engine import Engine


def _make_loaders(n=8, batch=4):
    """Синтетическая регрессия: x (1,8,8) → target = (x > 0)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 1, 8, 8, generator=g)
    y = (x > 0).float()
    ds = TensorDataset(x, y)
    return (DataLoader(ds, batch_size=batch),
            DataLoader(ds, batch_size=batch))


def _make_model():
    return torch.nn.Conv2d(1, 1, kernel_size=3, padding=1)


def _acc_stats(outputs, targets):
    return {"acc": ((outputs > 0) == (targets > 0)).float().mean().item()}


def _engine(**kwargs):
    train_loader, val_loader = _make_loaders()
    model = _make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    defaults = dict(model=model, train_loader=train_loader, val_loader=val_loader,
                    optimizer=optimizer, loss_fn=loss_fn, device="cpu",
                    verbose=False, extra_stats_fn=_acc_stats)
    defaults.update(kwargs)
    return Engine(**defaults)


def test_engine_fit_basic(tmp_path):
    """fit(): эпохи выполняются, лучшая модель сохраняется, best_loss конечен."""
    save_path = tmp_path / "best.pth"
    engine = _engine()
    result = engine.fit(epochs=2, save_path=str(save_path))

    assert save_path.exists()
    assert result["best_loss"] < float("inf")
    assert set(result) == {"best_loss", "train_logs"}


def test_engine_extra_stats_reported(tmp_path):
    """Доп. статистика (accuracy) усредняется и попадает в метрики эпохи."""
    log_path = tmp_path / "logs.json"
    engine = _engine()
    engine.fit(epochs=1, save_path=str(tmp_path / "best.pth"), log_path=str(log_path))

    metrics = engine.logger.epoch_logs.metrics
    assert len(metrics) == 1
    assert 0.0 <= metrics[0]["acc"] <= 1.0


def test_engine_early_stopping_threshold_zero(tmp_path):
    """Порог 0 → обучение немедленно останавливается, веса не сохраняются."""
    save_path = tmp_path / "best.pth"
    engine = _engine(early_stopping_threshold=0)
    result = engine.fit(epochs=5, save_path=str(save_path))

    assert result["best_loss"] == float("inf")
    assert not save_path.exists()


def test_engine_checkpoint_resume(tmp_path):
    """resume_from: состояние эпохи восстанавливается из чекпоинта."""
    ckpt = tmp_path / "ckpt.pth"
    engine = _engine()
    engine.fit(epochs=2, save_path=str(tmp_path / "best.pth"),
               save_checkpoint_path=str(ckpt))
    assert ckpt.exists()

    resumed = _engine()
    assert resumed.load_checkpoint(str(ckpt)) is True
    assert resumed.current_epoch >= 1
    assert resumed.best_loss < float("inf")


def test_engine_seed_sets_randomness():
    """seed не падает и фиксирует генераторы torch."""
    engine = _engine(seed=42)
    a = torch.randn(4)
    torch.manual_seed(42)
    b = torch.randn(4)
    assert torch.equal(a, b)