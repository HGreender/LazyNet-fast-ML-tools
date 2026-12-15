"""Публичный фасад библиотеки: «кинул папки — выбрал задачу и модель — получил результат».

Здесь же происходит регистрация встроенных моделей, лоссов и аугментаций
в реестрах, поэтому реестры — единственный источник правды для
`available()` и `fml.train(model=...)`.
"""
from __future__ import annotations

from typing import Any

from fast_ml_tools.registry import (
    AUGMENTATION_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    TASK_REGISTRY,
    Registry,
)
from fast_ml_tools.tasks import TaskSpec  # noqa: F401 (публичный re-export)
import fast_ml_tools.tasks.segmentation  # noqa: F401 (регистрация задачи segmentation)

# --- Встроенные модели ---------------------------------------------------------
from fast_ml_tools.ml.models import (
    efficientnetb4_unet,
    efficientnetb4_unet_1_channel,
    efficientnetb4_unetpp,
    efficientnetb4_unetpp_1_channel,
)
from fast_ml_tools.ml.losses import (
    DiceBCELoss,
    DiceFocalLoss,
    FocalLoss,
    IoUFocalLoss,
    LovaszBCELoss,
)
from fast_ml_tools.ml.augmentations import (
    get_grayscale_imagenet_augmentation,
    get_imagenet_encoder_augmentation,
    get_lungs_imagenet_encoder_augmentation,
    get_manga_panel_bubble_augmentation,
)

_BUILTIN_MODELS = {
    "efficientnetb4_unet": efficientnetb4_unet,
    "efficientnetb4_unet_1ch": efficientnetb4_unet_1_channel,
    "efficientnetb4_unet++": efficientnetb4_unetpp,
    "efficientnetb4_unet++_1ch": efficientnetb4_unetpp_1_channel,
}
_BUILTIN_LOSSES = {
    "focal": FocalLoss,
    "dice_bce": DiceBCELoss,
    "dice_focal": DiceFocalLoss,
    "iou_focal": IoUFocalLoss,
    "lovasz_bce": LovaszBCELoss,
}
_BUILTIN_AUGMENTATIONS = {
    "imagenet_encoder": get_imagenet_encoder_augmentation,
    "lungs_imagenet_encoder": get_lungs_imagenet_encoder_augmentation,
    "grayscale_imagenet": get_grayscale_imagenet_augmentation,
    "manga_panel_bubble": get_manga_panel_bubble_augmentation,
}

for _name, _factory in _BUILTIN_MODELS.items():
    MODEL_REGISTRY.register(_name)(_factory)
for _name, _factory in _BUILTIN_LOSSES.items():
    LOSS_REGISTRY.register(_name)(_factory)
for _name, _factory in _BUILTIN_AUGMENTATIONS.items():
    AUGMENTATION_REGISTRY.register(_name)(_factory)

_REGISTRIES: dict[str, Registry] = {
    "model": MODEL_REGISTRY,
    "loss": LOSS_REGISTRY,
    "task": TASK_REGISTRY,
    "augmentation": AUGMENTATION_REGISTRY,
}
# --- Декораторы регистрации (точка расширения) ---------------------------------

def register_model(name: str | None = None, *, aliases: list[str] | None = None):
    """Регистрирует фабрику модели: ``@register_model("my_vit_unet")``."""
    return MODEL_REGISTRY.register(name, aliases=aliases)


def register_loss(name: str | None = None, *, aliases: list[str] | None = None):
    """Регистрирует класс лосса: ``@register_loss("my_loss")``."""
    return LOSS_REGISTRY.register(name, aliases=aliases)


def register_task(name: str | None = None, *, aliases: list[str] | None = None):
    """Регистрирует TaskSpec: ``@register_task("pose")(TaskSpec(...))``."""
    return TASK_REGISTRY.register(name, aliases=aliases)


def register_augmentation(name: str | None = None, *, aliases: list[str] | None = None):
    """Регистрирует фабрику аугментаций: ``@register_augmentation("my_aug")``."""
    return AUGMENTATION_REGISTRY.register(name, aliases=aliases)


# --- Основные функции фасада ----------------------------------------------------

def available(kind: str = "model") -> list[str]:
    """Список доступных сущностей: kind ∈ {model, loss, task, augmentation}."""
    if kind not in _REGISTRIES:
        raise KeyError(f"Неизвестный kind: '{kind}'. Доступны: {sorted(_REGISTRIES)}")
    return _REGISTRIES[kind].available()


def train(task: str | None = None,
          model: str | None = None,
          loss: str | None = None,
          config: Any = None,
          **overrides: Any):
    """Создаёт готовую к обучению модель: выбрал задачу и модель — передал данные.

    Args:
        task: имя задачи из ``available("task")``; по умолчанию — дефолт задачи
            или "segmentation".
        model: имя модели из ``available("model")`` или готовый nn.Module;
            по умолчанию берётся дефолт задачи.
        loss: имя лосса из ``available("loss")`` или класс nn.Module;
            по умолчанию берётся дефолт задачи.
        config: ``TrainConfig`` — его параметры служат значениями по умолчанию;
            явные аргументы и **overrides имеют над ними приоритет (воспроизводимость).
        **overrides: остальные параметры задачи (папки с данными, размер
            изображения, тайлинг, эпохи и т.д.) — передаются builder'у задачи.

    Returns:
        Объект с API ``fit()`` / ``predict_*()`` (для segmentation — LazyNet).

    Пример::

        net = fml.train(
            task="segmentation",
            model="efficientnetb4_unet++",
            train_img_dirs=["data/imgs"],
            train_mask_dirs=["data/masks"],
        )
        net.fit()
    """
    if config is not None:
        # TrainConfig: параметры — значения по умолчанию; явные аргументы и
        # overrides приоритетнее
        params = dict(config.params)
        task = task if task is not None else config.task
        model = model if model is not None else params.pop("model_name", None)
        loss = loss if loss is not None else params.pop("loss_name", None)
        # image_size из JSON — список; builder'ам нужен tuple
        if isinstance(params.get("image_size"), list):
            params["image_size"] = tuple(params["image_size"])
        overrides = {**params, **overrides}

    task = task or "segmentation"
    spec = TASK_REGISTRY.get(task)
    if spec.builder is None:
        raise RuntimeError(f"У задачи '{task}' не задан builder")
    # Валидация имён модели/лосса — ответственность builder'а задачи:
    # для segmentation их выполнит LazyNet через реестры.
    return spec.builder(
        model=model or spec.default_model,
        loss=loss or spec.default_loss,
        **overrides,
    )


def load(task: str = "segmentation",
         weights: str = "./lazy_data/models/best_model.pth",
         model: str | None = None,
         **overrides: Any):
    """Загружает обученную модель из файла весов для инференса.

    Args:
        task: имя задачи.
        weights: путь к .pth с сохранёнными весами.
        model: имя архитектуры (должна совпадать с обучающей) или nn.Module.
        **overrides: параметры инференса (tile_size, mask_suffix и т.д.).
    """
    spec = TASK_REGISTRY.get(task)
    if spec.builder is None:
        raise RuntimeError(f"У задачи '{task}' не задан builder")
    return spec.builder(
        model=model or spec.default_model,
        loss=None,
        model_path=weights,
        **overrides,
    )


def predict(weights: str,
            input_dir: str,
            output_dir: str = "./lazy_data/predictions/",
            task: str = "segmentation",
            model: str | None = None,
            **overrides: Any):
    """Одна строка от весов до результатов: load() + predict_folder().

    Пример::

        fml.predict("best_model.pth", "new_images/", "out/")
    """
    net = load(task=task, weights=weights, model=model, **overrides)
    return net.predict_folder(input_dir, output_dir=output_dir)


def from_config(config_path: str, **overrides: Any):
    """Восстанавливает объект запуска из сохранённого конфига (воспроизводимость).

    Пример::

        net = fml.from_config("runs/run_config.json", model_path="runs/best.pth")
    """
    from fast_ml_tools.config import TrainConfig
    return TrainConfig.load(config_path).build(**overrides)