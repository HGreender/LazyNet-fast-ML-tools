"""Тесты реестров и фасада fast_ml_tools (без тяжёлых вычислений и загрузок весов)."""
import pytest
import torch.nn as nn

import fast_ml_tools as fml
from fast_ml_tools.tasks import TaskSpec


def test_available_lists_builtins():
    assert "efficientnetb4_unet" in fml.available("model")
    assert "efficientnetb4_unet++" in fml.available("model")
    assert "dice_bce" in fml.available("loss")
    assert "lovasz_bce" in fml.available("loss")
    assert "segmentation" in fml.available("task")
    assert "imagenet_encoder" in fml.available("augmentation")


def test_available_unknown_kind():
    with pytest.raises(KeyError):
        fml.available("nonsense")


def test_train_with_custom_registered_model():
    """Кастомная модель регистрируется декоратором и используется через фасад."""

    @fml.register_model("test_tiny_conv")
    def tiny_conv(classes, activation=None):
        n_classes = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Conv2d(3, n_classes, kernel_size=3, padding=1)

    net = fml.train(task="segmentation", model="test_tiny_conv", loss="dice_bce")
    assert isinstance(net, fml.SegmentationNet)
    assert isinstance(net.model, nn.Conv2d)


def test_train_unknown_names_raise():
    with pytest.raises(ValueError):  # SegmentationNet валидирует имя через реестры
        fml.train(task="segmentation", model="no_such_model", loss="dice_bce")
    with pytest.raises(KeyError):    # реестр задач
        fml.train(task="no_such_task")


def test_register_custom_task_and_train():
    """Новая задача добавляется TaskSpec'ом без изменения ядра."""

    def builder(model=None, loss=None, **kwargs):
        return {"model": model, "loss": loss, "kwargs": kwargs}

    fml.register_task("test_echo_task")(TaskSpec(
        name="test_echo_task",
        description="Тестовая задача-заглушка",
        default_model="m1",
        default_loss="l1",
        builder=builder,
    ))

    result = fml.train(task="test_echo_task", image_size=(256, 256))
    assert result == {"model": "m1", "loss": "l1", "kwargs": {"image_size": (256, 256)}}

    result = fml.train(task="test_echo_task", model="custom", loss="custom_loss")
    assert result["model"] == "custom"
    assert result["loss"] == "custom_loss"


def test_duplicate_registration_raises():
    @fml.register_model("test_dup_model")
    def dup_model(classes, activation=None):
        return nn.Conv2d(3, classes, 1)

    with pytest.raises(ValueError):
        fml.register_model("test_dup_model")(nn.Conv2d)
