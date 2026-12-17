"""Тесты генерик-движка обучения (lazyvision.engine.Engine)."""
import torch
from torch.utils.data import DataLoader, TensorDataset

from lazyvision.engine import Engine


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
    _engine(seed=42)
    a = torch.randn(4)
    torch.manual_seed(42)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_engine_bn_recalibration_eval_mode(tmp_path):
    """BN-рекалибровка: после fit() eval-режим различает входы и классифицирует.

    Регрессия (баг: BN-модели не предсказывали после обучения). Во время
    обучения веса меняются, а EMA running stats отстают; eval-режим
    (predict/валидация) нормализовал устаревшими статистиками и давал
    одинаковый/случайный вывод для любых входов. Рекалибровка (включена по
    умолчанию) синхронизирует stats с финальными весами — eval-режим начинает
    работать. На тривиально разделимых данных (нули vs единицы) проверяем,
    что eval-выходы различаются и классифицируются верно.
    """
    from torch.utils.data import DataLoader, TensorDataset

    g = torch.Generator().manual_seed(0)
    n = 8
    zeros = torch.zeros(n, 1, 8, 8) + 1e-3 * torch.randn(n, 1, 8, 8, generator=g)
    ones = torch.ones(n, 1, 8, 8) + 1e-3 * torch.randn(n, 1, 8, 8, generator=g)
    x = torch.cat([zeros, ones], 0)
    y = torch.tensor([0] * n + [1] * n)
    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.BatchNorm2d(8),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(8 * 64, 2),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    engine = Engine(model=model, train_loader=loader, val_loader=loader,
                    optimizer=opt, loss_fn=torch.nn.CrossEntropyLoss(),
                    device="cpu", verbose=False)
    engine.fit(epochs=15, save_path=str(tmp_path / "best.pth"))

    model.eval()
    with torch.no_grad():
        out_zero = model(torch.zeros(1, 1, 8, 8))
        out_one = model(torch.ones(1, 1, 8, 8))
    # Ключевое: eval-режим не коллапсировал — выходы для разных входов различаются
    assert not torch.allclose(out_zero, out_one), \
        "eval-режим даёт одинаковый вывод для разных входов (BN не рекалиброван)"
    # И классифицирует верно
    assert int(out_zero.argmax()) == 0
    assert int(out_one.argmax()) == 1


def test_engine_recalibrate_bn_unit(tmp_path):
    """_recalibrate_bn: False без BN; True + изменение running stats при наличии BN."""
    from torch.utils.data import DataLoader, TensorDataset

    x = torch.randn(8, 1, 8, 8)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
    loader = DataLoader(TensorDataset(x, y), batch_size=4)
    opt_loss = torch.nn.CrossEntropyLoss()

    # Без BN -> False, ничего не меняем
    no_bn = torch.nn.Conv2d(1, 4, 3, padding=1)
    eng_nobn = Engine(model=no_bn, train_loader=loader, val_loader=loader,
                      optimizer=torch.optim.AdamW(no_bn.parameters(), lr=1e-3),
                      loss_fn=opt_loss, device="cpu", verbose=False)
    assert eng_nobn._recalibrate_bn() is False

    # С BN -> True, running stats меняются в сторону статистик данных
    with_bn = torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1),
                                  torch.nn.BatchNorm2d(4), torch.nn.ReLU(),
                                  torch.nn.Flatten(), torch.nn.Linear(4 * 64, 2))
    eng_bn = Engine(model=with_bn, train_loader=loader, val_loader=loader,
                    optimizer=torch.optim.AdamW(with_bn.parameters(), lr=1e-3),
                    loss_fn=opt_loss, device="cpu", verbose=False)
    bn = next(m for m in with_bn.modules()
              if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    before = bn.running_var.clone()
    assert eng_bn._recalibrate_bn() is True
    assert not torch.equal(before, bn.running_var)
