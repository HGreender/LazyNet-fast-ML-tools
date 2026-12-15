"""Тесты задачи классификации (расширяемость архитектуры без правки ядра)."""
import os

import cv2
import numpy as np
import pytest

import fast_ml_tools as fml
from fast_ml_tools.tasks.classification import (CLASSIFICATION_TASK,
                                                ClassDirsDataset,
                                                ClassificationNet)


@pytest.fixture
def class_dirs(tmp_path):
    """Синтетический датасет: 2 класса по 4 изображения 32x32."""
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    for cls in ("cats", "dogs"):
        cls_dir = root / cls
        cls_dir.mkdir(parents=True)
        for i in range(4):
            img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(cls_dir / f"{cls}_{i}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return str(root)


def test_classification_task_registered():
    assert "classification" in fml.TASK_REGISTRY
    assert fml.TASK_REGISTRY.get("classification") is CLASSIFICATION_TASK


def test_torchvision_models_registered():
    for name in ("resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small"):
        assert name in fml.MODEL_REGISTRY


def test_class_dirs_dataset(class_dirs):
    ds = ClassDirsDataset(class_dirs)
    assert ds.classes == ["cats", "dogs"]
    assert len(ds) == 8
    img, label = ds[0]
    assert img.shape == (32, 32, 3)
    assert label in (0, 1)


def test_classification_train_and_predict(class_dirs, tmp_path):
    """Полный цикл: обучение 1 эпохи на CPU + предикт одного изображения."""
    net = ClassificationNet(
        model_name="mobilenet_v3_small",
        train_dir=class_dirs,
        image_size=(32, 32),
        epochs=1,
        batch_size=2,
        device_id=-1,  # CPU
        num_workers=0,
        verbose=False,
    )
    save_path = tmp_path / "clf.pth"
    net.fit(save_model_path=str(save_path))
    assert save_path.exists()
    assert net.classes == ["cats", "dogs"]

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    preds = net.predict_image(img, top_k=2)
    assert len(preds) == 2
    assert all(isinstance(p, tuple) and len(p) == 2 for p in preds)
    assert all(name in ("cats", "dogs") for name, _ in preds)


def test_classification_with_multiple_classes(tmp_path):
    """Регрессия: модель должна создаваться с реальным числом классов (N!=2)."""
    root = tmp_path / "data3"
    rng = np.random.default_rng(1)
    for cls in ("a", "b", "c", "d"):  # 4 класса
        cls_dir = root / cls
        cls_dir.mkdir(parents=True)
        for i in range(2):
            img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(cls_dir / f"{cls}_{i}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    net = ClassificationNet(
        model_name="mobilenet_v3_small",
        train_dir=str(root),
        image_size=(32, 32),
        epochs=1,
        batch_size=2,
        device_id=-1,
        num_workers=0,
        verbose=False,
    )
    # финальная голова модели должна соответствовать числу классов
    assert net.classes == ["a", "b", "c", "d"]
    out_features = net.model.classifier[-1].out_features
    assert out_features == 4

    net.fit(save_model_path=str(tmp_path / "clf4.pth"))
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    preds = net.predict_image(img, top_k=4)
    assert len(preds) == 4
    assert all(name in ("a", "b", "c", "d") for name, _ in preds)


def test_classification_via_facade(class_dirs, tmp_path):
    """fml.train(task='classification', ...) собирает ClassificationNet."""
    net = fml.train(task="classification",
                    model="mobilenet_v3_small",
                    train_dir=class_dirs,
                    image_size=(32, 32),
                    epochs=1,
                    batch_size=2,
                    device_id=-1,
                    num_workers=0,
                    verbose=False)
    assert isinstance(net, ClassificationNet)


def test_classification_predict_folder(class_dirs, tmp_path):
    net = ClassificationNet(
        model_name="mobilenet_v3_small",
        train_dir=class_dirs,
        image_size=(32, 32),
        epochs=1,
        batch_size=2,
        device_id=-1,
        num_workers=0,
        verbose=False,
    )
    net.fit(save_model_path=str(tmp_path / "clf.pth"))

    out_csv = net.predict_folder(class_dirs, output_dir=str(tmp_path / "pred"))
    assert os.path.exists(out_csv)
    with open(out_csv) as f:
        content = f.read()
    assert "file" in content and "class" in content and "prob" in content