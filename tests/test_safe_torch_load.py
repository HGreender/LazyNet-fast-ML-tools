"""Тесты safe_torch_load: безопасный режим по умолчанию + fallback с предупреждением."""
import pytest
import torch

from fast_ml_tools.engine import safe_torch_load


class Weird:
    """Нестандартный объект (module-level: torch.save не сохраняет локальные классы)."""


def test_loads_state_dict_weights_only(tmp_path):
    """Обычный state_dict грузится в безопасном режиме без предупреждений."""
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "model.pth"
    torch.save(model.state_dict(), path)

    state = safe_torch_load(path, "cpu")
    assert set(state.keys()) == {"weight", "bias"}


def test_falls_back_with_warning_on_non_standard_content(tmp_path):
    """Чекпоинт с нестандартным объектом — fallback на weights_only=False + warning."""
    path = tmp_path / "weird.pth"
    torch.save({"obj": Weird()}, path)

    with pytest.warns(UserWarning, match="weights_only"):
        data = safe_torch_load(path, "cpu")
    assert isinstance(data["obj"], Weird)


def test_checkpoint_roundtrip(tmp_path):
    """Полный чекпоинт Engine (model+optimizer+epoch) грузится безопасно."""
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "ckpt.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": 3,
        "best_loss": 0.5,
    }, path)

    ckpt = safe_torch_load(path, "cpu")
    assert ckpt["epoch"] == 3
    assert ckpt["best_loss"] == 0.5
