"""Регрессия: относительные пути к данным при name=... не должны резолвиться
относительно производного base_dir=runs/<name> (README-пример lv.run("data/", name=...))."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import lazyvision as lv


def _write_img(path, size=16):
    rng = np.random.default_rng(abs(hash(str(path))) % 2**32)
    img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


@pytest.fixture
def clf_workspace(tmp_path):
    """cwd-воркспейс: data/ (ImageFolder) + test/."""
    root = tmp_path / "data"
    for cls in ("cats", "dogs"):
        (root / cls).mkdir(parents=True)
        for i in range(2):
            _write_img(root / cls / f"{cls}_{i}.png")
    test = tmp_path / "test"
    test.mkdir()
    for i in range(2):
        _write_img(test / f"q_{i}.png")
    return tmp_path


def test_train_relative_data_with_name(clf_workspace, monkeypatch):
    """lv.train(data="data", name="exp") — данные ищутся в cwd, артефакты в runs/exp."""
    monkeypatch.chdir(clf_workspace)
    net = lv.train(data="data", name="exp", model="mobilenet_v3_small",
                   image_size=(16, 16), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net, lv.ClassificationNet)
    assert net.classes == ["cats", "dogs"]
    # base_dir выведен из name (каталог runs/exp создастся при fit())
    assert Path(os.fspath(net.base_dir)) == Path("runs") / "exp"


def test_run_relative_data_and_test_dir(clf_workspace, monkeypatch):
    """lv.run("data", name=..., test_dir="test") — оба относительных пути в cwd."""
    monkeypatch.chdir(clf_workspace)
    result = lv.run("data", name="exp2", test_dir="test", model="mobilenet_v3_small",
                    image_size=(16, 16), epochs=1, batch_size=2,
                    device_id=-1, num_workers=0, verbose=False)
    assert result.model_path is not None
    assert Path(result.model_path).exists()
    assert result.has_predictions
    assert result.config_path is not None and Path(result.config_path).exists()

