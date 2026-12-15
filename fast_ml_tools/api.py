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
from fast_ml_tools.paths import PathArg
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
          base_dir: PathArg = None,
          **overrides: Any):
    """Создаёт готовую к обучению модель: выбрал задачу и модель — передал данные.

    Все пути (папки с данными, веса) принимаются как ``str``, так и
    ``pathlib.Path``. Относительные пути резолвятся относительно ``base_dir``
    внутри библиотеки — ``os.path.join`` на стороне пользователя не нужен:

        net = fml.train(
            task="segmentation",
            model="efficientnetb4_unet++",
            base_dir="./runs/exp1",
            train_img_dirs=["imgs"],       # → ./runs/exp1/imgs
            train_mask_dirs=["masks"],     # → ./runs/exp1/masks
        )

    Args:
        task: имя задачи из ``available("task")``; по умолчанию — дефолт задачи
            или "segmentation".
        model: имя модели из ``available("model")`` или готовый nn.Module;
            по умолчанию берётся дефолт задачи.
        loss: имя лосса из ``available("loss")`` или класс nn.Module;
            по умолчанию берётся дефолт задачи.
        config: ``TrainConfig`` — его параметры служат значениями по умолчанию;
            явные аргументы и **overrides имеют над ними приоритет (воспроизводимость).
        base_dir: базовая папка для относительных путей (данные, веса, артефакты).
        **overrides: остальные параметры задачи (папки с данными, размер
            изображения, тайлинг, эпохи и т.д.) — передаются builder'у задачи.

    Returns:
        Объект с API ``fit()`` / ``predict_*()`` (для segmentation — LazyNet).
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
    kwargs = dict(model=model or spec.default_model,
                  loss=loss or spec.default_loss,
                  **overrides)
    # base_dir передаём только если задан — кастомные builder'ы со строгими
    # сигнатурами не ломаются
    if base_dir is not None:
        kwargs["base_dir"] = base_dir
    return spec.builder(**kwargs)


def load(task: str = "segmentation",
         weights: PathArg = "./lazy_data/models/best_model.pth",
         model: str | None = None,
         base_dir: PathArg = None,
         **overrides: Any):
    """Загружает обученную модель из файла весов для инференса.

    Args:
        task: имя задачи.
        weights: путь к .pth с сохранёнными весами (``str`` или ``Path``;
            относительный путь резолвится относительно ``base_dir``).
        model: имя архитектуры (должна совпадать с обучающей) или nn.Module.
        base_dir: базовая папка для относительных путей.
        **overrides: параметры инференса (tile_size, mask_suffix и т.д.).
    """
    spec = TASK_REGISTRY.get(task)
    if spec.builder is None:
        raise RuntimeError(f"У задачи '{task}' не задан builder")
    kwargs = dict(model=model or spec.default_model,
                  loss=None,
                  model_path=weights,
                  **overrides)
    if base_dir is not None:
        kwargs["base_dir"] = base_dir
    return spec.builder(**kwargs)


def predict(weights: PathArg,
            input_dir: PathArg,
            output_dir: PathArg = "./lazy_data/predictions/",
            task: str = "segmentation",
            model: str | None = None,
            base_dir: PathArg = None,
            predict_kwargs: dict | None = None,
            **overrides: Any):
    """Одна строка от весов до результатов: load() + predict_folder().

    Пути принимаются как ``str``, так и ``Path``; относительные пути
    резолвятся относительно ``base_dir`` внутри библиотеки.

    Args:
        weights: путь к .pth с весами.
        input_dir: папка с изображениями.
        output_dir: папка для результатов (masks/, overlays/, concat/).
        task: имя задачи.
        model: имя архитектуры или nn.Module.
        base_dir: базовая папка для относительных путей.
        predict_kwargs: аргументы, передаваемые в ``predict_folder``
            (threshold, save_masks, batch_size и т.д.).
        **overrides: параметры инициализации модели (tile_size и т.д.).

    Пример::

        # без base_dir — любой str или Path
        fml.predict("best_model.pth", "new_images/", "out/")

        # с base_dir — относительные пути внутри OUT_DIR
        fml.predict(weights="models/best_model.pth",
                    input_dir="new_images",
                    output_dir="predictions",
                    base_dir=OUT_DIR)
    """
    net = load(task=task, weights=weights, model=model,
               base_dir=base_dir, **overrides)
    return net.predict_folder(input_dir, output_dir=output_dir,
                              **(predict_kwargs or {}))


def from_config(config_path: PathArg, **overrides: Any):
    """Восстанавливает объект запуска из сохранённого конфига (воспроизводимость).

    Пример::

        net = fml.from_config("runs/run_config.json", model_path="runs/best.pth")
    """
    from fast_ml_tools.config import TrainConfig
    return TrainConfig.load(config_path).build(**overrides)