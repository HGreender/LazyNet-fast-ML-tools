"""Публичный фасад библиотеки: «кинул папки — выбрал задачу и модель — получил результат».

Здесь происходит регистрация встроенных моделей, лоссов и аугментаций
в реестрах, поэтому реестры — единственный источник правды для
``available()`` и ``lv.train(model=...)``.

Модуль лёгкий: встроенные фабрики регистрируются ленивыми обёртками и
импортируют torch/smp/albumentations только при первом создании объекта —
``import lazyvision`` не тянет тяжёлый стек.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import lazyvision.tasks.segmentation  # noqa: F401 (регистрация задачи segmentation)
from lazyvision.data.detectors import register_detector  # noqa: F401 (публичный re-export)
from lazyvision.paths import PathArg, resolve_path
from lazyvision.registry import (
    AUGMENTATION_REGISTRY,
    LOSS_REGISTRY,
    MODEL_REGISTRY,
    TASK_REGISTRY,
    Registry,
)
from lazyvision.tasks import TaskSpec  # noqa: F401 (публичный re-export)

# --- Встроенные сущности: декларативная регистрация ----------------------------
# Фабрика — ленивая строка "module:attr" (импортируется при первом создании),
# метаданные (task, in_channels, pretrained) — для фильтрации по задаче,
# ранней валидации task↔model и справки info(). import lazyvision не тянет
# тяжёлый стек: на этапе импорта хранятся только строки.

_BUILTIN_MODELS = {
    # name: ("module:attr", in_channels)
    "efficientnetb4_unet": ("lazyvision.ml.models:efficientnetb4_unet", 3),
    "efficientnetb4_unet_1ch": ("lazyvision.ml.models:efficientnetb4_unet_1_channel", 1),
    "efficientnetb4_unet++": ("lazyvision.ml.models:efficientnetb4_unetpp", 3),
    "efficientnetb4_unet++_1ch": ("lazyvision.ml.models:efficientnetb4_unetpp_1_channel", 1),
}
_BUILTIN_LOSSES = {
    "focal": "lazyvision.ml.losses:FocalLoss",
    "dice_bce": "lazyvision.ml.losses:DiceBCELoss",
    "dice_focal": "lazyvision.ml.losses:DiceFocalLoss",
    "iou_focal": "lazyvision.ml.losses:IoUFocalLoss",
    "lovasz_bce": "lazyvision.ml.losses:LovaszBCELoss",
}
_BUILTIN_AUGMENTATIONS = {
    "imagenet_encoder": "lazyvision.ml.augmentations:get_imagenet_encoder_augmentation",
    "lungs_imagenet_encoder": "lazyvision.ml.augmentations:get_lungs_imagenet_encoder_augmentation",
    "grayscale_imagenet": "lazyvision.ml.augmentations:get_grayscale_imagenet_augmentation",
    "manga_panel_bubble": "lazyvision.ml.augmentations:get_manga_panel_bubble_augmentation",
}

for _name, (_factory, _in_ch) in _BUILTIN_MODELS.items():
    MODEL_REGISTRY.add(_name, _factory, task="segmentation",
                       in_channels=_in_ch, pretrained="imagenet")
for _name, _factory in _BUILTIN_LOSSES.items():
    LOSS_REGISTRY.add(_name, _factory, task="segmentation")
for _name, _factory in _BUILTIN_AUGMENTATIONS.items():
    AUGMENTATION_REGISTRY.add(_name, _factory, task="segmentation")

_REGISTRIES: dict[str, Registry] = {
    "model": MODEL_REGISTRY,
    "loss": LOSS_REGISTRY,
    "task": TASK_REGISTRY,
    "augmentation": AUGMENTATION_REGISTRY,
}
# --- Декораторы регистрации (точка расширения) ---------------------------------

def register_model(name: str | None = None, *, aliases: list[str] | None = None,
                   factory: Any = None, **metadata: Any):
    """Регистрирует фабрику модели: ``@register_model("my_vit_unet", task="segmentation")``.

    Фабрика может быть callable (новый контракт ``factory(ctx)`` или legacy
    ``factory(classes, activation)`` — адаптируется по сигнатуре) либо строкой
    ``"module:attr"`` (декларативная регистрация с ленивым импортом).
    Метаданные (``task``, ``in_channels``, ``pretrained`` и др.) используются
    для фильтрации по задаче, ранней валидации и справки ``info()``.

    Контракт фабрики можно задать ЯВНО метаданными ``contract="ctx"`` /
    ``contract="legacy"`` — это приоритетнее эвристики сигнатуры (полезна для
    фабрик со случайным параметром по имени ``classes``/``activation``).
    Повторная регистрация имени запрещена по умолчанию; ``overwrite=True``
    разрешает замену записи.

    Два способа вызова:
      * декоратор: ``@register_model("name", task=...)`` над factory;
      * императивно: ``register_model("name", factory="module:attr", task=...)``.
    """
    decorator = MODEL_REGISTRY.register(name, aliases=aliases, **metadata)
    if factory is not None:
        return decorator(factory)
    return decorator


def register_loss(name: str | None = None, *, aliases: list[str] | None = None, **metadata: Any):
    """Регистрирует класс лосса: ``@register_loss("my_loss", task="segmentation")``."""
    return LOSS_REGISTRY.register(name, aliases=aliases, **metadata)


def register_task(name: str | None = None, *, aliases: list[str] | None = None, **metadata: Any):
    """Регистрирует TaskSpec: ``@register_task("pose")(TaskSpec(...))``."""
    return TASK_REGISTRY.register(name, aliases=aliases, **metadata)


def register_augmentation(name: str | None = None, *, aliases: list[str] | None = None, **metadata: Any):
    """Регистрирует фабрику аугментаций: ``@register_augmentation("my_aug")``."""
    return AUGMENTATION_REGISTRY.register(name, aliases=aliases, **metadata)


# --- Основные функции фасада ----------------------------------------------------

def available(kind: str = "model", task: str | None = None) -> list[str]:
    """Список доступных сущностей: kind ∈ {model, loss, task, augmentation}.

    При заданной ``task`` — только сущности, совместимые с задачей
    (записи реестра с метаданными ``task``; кастомные без метаданных
    видны всегда)::

        lv.available("model", task="classification")
    """
    if kind not in _REGISTRIES:
        raise KeyError(f"Неизвестный kind: '{kind}'. Доступны: {sorted(_REGISTRIES)}")
    return _REGISTRIES[kind].available(task=task)


def info(name: str, kind: str = "model") -> dict:
    """Справка о записи реестра: имя, задача, фабрика и все метаданные.

        lv.info("efficientnetb4_unet")  # {'task': 'segmentation', 'in_channels': 3, ...}
        lv.info("resnet18", kind="model")

    Полезно для отладки и для ``lazyvision info <name>`` в CLI.
    """
    if kind not in _REGISTRIES:
        raise KeyError(f"Неизвестный kind: '{kind}'. Доступны: {sorted(_REGISTRIES)}")
    return _REGISTRIES[kind].info(name)


def train(task: str | None = None,
          model: str | None = None,
          loss: str | None = None,
          config: Any = None,
          base_dir: PathArg | None = None,
          data: PathArg | None = None,
          name: str | None = None,
          **overrides: Any):
    """Создаёт готовую к обучению модель: выбрал задачу и модель — передал данные.

    «Кинул папку»: вместо явного указания задачи и папок можно передать
    путь к папке с данными — библиотека сама определит формат и задачу::

        net = lv.train("data/")        # ImageFolder или img+mask — по структуре
        net.fit()

    Все пути (папки с данными, веса) принимаются как ``str``, так и
    ``pathlib.Path``. Относительные пути резолвятся относительно ``base_dir``
    внутри библиотеки — ``os.path.join`` на стороне пользователя не нужен:

        net = lv.train(
            task="segmentation",
            model="efficientnetb4_unet++",
            base_dir="./runs/exp1",
            train_img_dirs=["imgs"],       # → ./runs/exp1/imgs
            train_mask_dirs=["masks"],     # → ./runs/exp1/masks
        )

    Args:
        task: имя задачи из ``available("task")``; по умолчанию — дефолт задачи
            или "segmentation". Может быть путём к папке с данными (тогда
            задача определяется автоматически).
        model: имя модели из ``available("model")`` или готовый nn.Module;
            по умолчанию берётся дефолт задачи.
        loss: имя лосса из ``available("loss")`` или класс nn.Module;
            по умолчанию берётся дефолт задачи.
        config: ``TrainConfig`` — его параметры служат значениями по умолчанию;
            явные аргументы и **overrides имеют над ними приоритет (воспроизводимость).
        base_dir: базовая папка для относительных путей (данные, веса, артефакты).
        data: папка с данными для автоопределения формата (эквивалент
            ``task=<путь>``, если task не является именем зарегистрированной задачи).
        name: имя запуска — артефакты собираются в ``runs/<name>/`` (если
            ``base_dir`` не задан явно).
        **overrides: остальные параметры задачи (папки с данными, размер
            изображения, тайлинг, эпохи и т.д.) — передаются builder'у задачи.

    Returns:
        Объект с API ``fit()`` / ``predict_*()`` (наследник ``FastModel``).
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

    # «Кинул папку»: task или data — путь к существующей папке с данными.
    # Резолвим ДО вывода name → base_dir: относительный путь к данным не
    # должен уезжать в производный runs/<name>/ (README-пример lv.run("data/", name=...))
    data_dir = _resolve_data_dir(task, data, base_dir)
    if data_dir is not None:
        # Абсолютизируем: пути из data_spec.params (train_img_dirs и т.п.)
        # не должны зависеть от производного base_dir=runs/<name>
        data_dir = Path(os.fspath(data_dir)).resolve()
        from lazyvision.data import detect_data
        data_spec = detect_data(data_dir)
        if task is None or task not in TASK_REGISTRY:
            task = data_spec.task
        # явные аргументы пользователя приоритетнее автоопределения
        overrides = {**data_spec.params, **overrides}

    # Run: имя запуска собирает артефакты в runs/<name>/ (веса, run_config.json,
    # логи) — явный base_dir приоритетнее
    if name is not None and base_dir is None:
        base_dir = os.path.join("runs", name)

    task = task or "segmentation"

    # Ранняя валидация: если метаданные модели указывают другую задачу —
    # ошибка до обучения, а не непонятный падение на первом forward
    _validate_model_task(model, task)

    task_spec = cast("TaskSpec", TASK_REGISTRY.get(task))
    if task_spec.builder is None:
        raise RuntimeError(f"У задачи '{task}' не задан builder")
    # Валидация имён модели/лосса — ответственность builder'а задачи:
    # для segmentation их выполнит SegmentationNet через реестры.
    # Приоритет: дефолты задачи < config/autodetect < явные overrides
    kwargs: dict[str, Any] = dict(model=model or task_spec.default_model,
                                  loss=loss or task_spec.default_loss)
    kwargs.update(task_spec.defaults)
    kwargs.update(overrides)
    # base_dir передаём только если задан — кастомные builder'ы со строгими
    # сигнатурами не ломаются
    if base_dir is not None:
        kwargs["base_dir"] = base_dir
    return task_spec.builder(**kwargs)


def _resolve_data_dir(task: str | None,
                      data: PathArg | None,
                      base_dir: PathArg | None):
    """Путь к папке данных для автоопределения, либо ``None``.

    ``data`` приоритетнее ``task``; ``task`` трактуется как путь, только
    если это не имя зарегистрированной задачи и папка существует.
    """
    if data is not None:
        return resolve_path(data, base_dir)
    if (task is not None and task not in TASK_REGISTRY
            and os.path.isdir(os.fspath(task))):
        return resolve_path(task, base_dir)
    return None


def _validate_model_task(model: Any, task: str) -> None:
    """Ранняя ошибка, если метаданные модели несовместимы с задачей.

    Кастомные модели без метаданных ``task`` пропускаются (видны всегда).
    """
    if not isinstance(model, str) or model not in MODEL_REGISTRY:
        return
    model_task = MODEL_REGISTRY.get_metadata(model).get("task")
    if model_task is not None and model_task != task:
        raise ValueError(
            f"Модель '{model}' предназначена для задачи '{model_task}', "
            f"но запрошена задача '{task}'. "
            f"Модели, доступные для '{task}': {available('model', task=task)}")


def load(task: str = "segmentation",
         weights: PathArg = "./fml_data/models/best_model.pth",
         model: str | None = None,
         base_dir: PathArg | None = None,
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
    task_spec = cast("TaskSpec", TASK_REGISTRY.get(task))
    if task_spec.builder is None:
        raise RuntimeError(f"У задачи '{task}' не задан builder")
    kwargs = dict(model=model or task_spec.default_model,
                  loss=None,
                  model_path=weights,
                  **overrides)
    if base_dir is not None:
        kwargs["base_dir"] = base_dir
    return task_spec.builder(**kwargs)


# Ключи тренировочных данных, не нужные для инференса (при магическом predict
# папки с данными не требуются — число классов берётся из конфига; COCO-
# аннотации при инференсе тоже не нужны и могут отсутствовать на диске)
_TRAIN_DATA_KEYS = ("train_img_dirs", "train_mask_dirs", "val_img_dirs",
                    "val_mask_dirs", "train_dir", "val_dir",
                    "coco_ann_file", "coco_image_dir", "coco_categories",
                    "coco_masks_dir")


def _restore_run(cfg, model_path: PathArg | None = None, **overrides):
    """Восстанавливает объект запуска из ``TrainConfig`` без тренировочных данных.

    В отличие от ``cfg.build()`` (полное восстановление для обучения), здесь
    папки с данными исключаются — достаточно для инференса. Параметры модели
    (model_name, loss_name, classes, tile_size, image_size и т.д.) берутся из
    конфига, поэтому архитектура и preprocessing восстанавливаются точно.
    """
    params = {k: v for k, v in cfg.params.items() if k not in _TRAIN_DATA_KEYS}
    if isinstance(params.get("image_size"), list):
        params["image_size"] = tuple(params["image_size"])
    params.update(overrides)
    model = params.pop("model_name", None)
    loss = params.pop("loss_name", None)
    if model_path is not None:
        params["model_path"] = model_path
    return train(task=cfg.task, model=model, loss=loss, **params)


def predict(weights: PathArg,
            input_dir: PathArg,
            output_dir: PathArg = "./fml_data/predictions/",
            task: str | None = None,
            model: str | None = None,
            base_dir: PathArg | None = None,
            predict_kwargs: dict | None = None,
            **overrides: Any):
    """Одна строка от весов до результатов — задача и архитектура восстанавливаются сами.

    «Магия весов»: если рядом с весами лежит ``run_config.json`` (его пишет
    ``fit(auto_save_config=True)``), задача и все параметры запуска берутся
    оттуда — ``task``/``model`` указывать не нужно::

        lv.predict("runs/latest/best.pth", "new_images/", "out/")

    Если конфига нет — используются явные ``task`` (по умолчанию
    "segmentation") и ``model``. Пути принимаются как ``str``, так и ``Path``;
    относительные пути резолвятся относительно ``base_dir``.

    Args:
        weights: путь к .pth с весами.
        input_dir: папка с изображениями.
        output_dir: папка для результатов (masks/, overlays/, concat/ или CSV).
        task: имя задачи; ``None`` — попробовать восстановить из run_config.json.
        model: имя архитектуры или nn.Module (когда конфига нет).
        base_dir: базовая папка для относительных путей.
        predict_kwargs: аргументы для ``predict_folder`` (threshold, batch_size и т.д.).
        **overrides: параметры инициализации модели (tile_size и т.д.).
    """
    resolved_weights = resolve_path(weights, base_dir)
    if resolved_weights is None:
        raise ValueError("predict: путь к весам не задан")
    config_path = resolved_weights.parent / "run_config.json"

    if task is None and config_path.exists():
        # Магия весов: восстанавливаем запуск из run_config.json рядом с весами
        from lazyvision.config import TrainConfig
        cfg = TrainConfig.load(config_path)
        net = _restore_run(cfg, model_path=resolved_weights, **overrides)
    else:
        net = load(task=task or "segmentation", weights=resolved_weights, model=model,
                   base_dir=base_dir, **overrides)

    # Канон контракта FastModel: predict() — базовый класс делегирует
    # в predict_folder(), если наследник не переопределил predict()
    return net.predict(input_dir, output_dir=output_dir,
                       **(predict_kwargs or {}))


def from_config(config_path: PathArg, **overrides: Any):
    """Восстанавливает объект запуска из сохранённого конфига (воспроизводимость).

    Пример::

        net = lv.from_config("runs/run_config.json", model_path="runs/best.pth")
    """
    from lazyvision.config import TrainConfig
    return TrainConfig.load(config_path).build(**overrides)


@dataclass
class RunResult:
    """Результат ``lv.run()``: пути артефактов одного запуска.

    Поддерживает dict-доступ для обратной совместимости:
    ``result["model_path"]``, ``result.get("predictions")``,
    ``"predictions" in result``; ``to_dict()`` — обычный dict.

    Семантика ключей повторяет dict-результат до рефакторинга:
    ``config_path``/``metadata_path`` присутствуют только при заданном
    ``model_path``; ``predictions`` — если был задан ``test_dir``
    (даже если ``predict()`` вернул ``None``; см. ``has_predictions``).
    """

    model_path: str | None = None
    config_path: str | None = None
    metadata_path: str | None = None
    predictions: Any = None
    has_predictions: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Dict путей артефактов (семантика ключей как у dict-результата)."""
        data: dict[str, Any] = {"model_path": self.model_path}
        if self.model_path is not None:
            data["config_path"] = self.config_path
            data["metadata_path"] = self.metadata_path
        if self.has_predictions or self.predictions is not None:
            data["predictions"] = self.predictions
        return data

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def items(self):
        return self.to_dict().items()

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict()

    def __iter__(self):
        return iter(self.to_dict())


def run(data: PathArg,
        task: str | None = None,
        model: str | None = None,
        loss: str | None = None,
        name: str | None = None,
        test_dir: PathArg | None = None,
        base_dir: PathArg | None = None,
        fit_kwargs: dict | None = None,
        predict_kwargs: dict | None = None,
        **overrides: Any):
    """Одна строка «кинул папку и ушёл»: train → fit → (опционально) predict.

    Финальная точка принципа «минимум кода»: пользователь видит результат,
    а не объект. ``name`` собирает артефакты в ``runs/<name>/`` (веса,
    ``run_config.json``, логи); ``test_dir`` — папка для немедленного
    инференса после обучения (результаты сохраняются по задаче:
    masks/overlays/concat для сегментации, CSV — для классификации).

    Пример::

        result = lv.run("data/", name="exp1", test_dir="test/")
        # {'model_path': ..., 'config_path': ..., 'metadata_path': ...,
        #  'predictions': ...}

    Args:
        data: папка с данными (формат и задача определяются автоматически).
        task / model / loss: явный выбор задачи/модели/лосса (по умолчанию —
            автоопределение и дефолты задачи).
        name: имя запуска (артефакты в ``runs/<name>/``).
        test_dir: папка для инференса после обучения (``None`` — пропустить).
        base_dir: базовая папка (приоритетнее ``name``).
        fit_kwargs: аргументы ``fit()`` (пути сохранения весов/логов и т.п.).
        predict_kwargs: аргументы ``predict()`` (output_dir, threshold и т.п.).
        **overrides: остальные параметры задачи (epochs, batch_size, ...).

    Returns:
        :class:`RunResult` — пути артефактов: ``model_path``, ``config_path``,
        ``metadata_path`` (``run_metadata.json`` — итог обучения),
        ``predictions`` (если задан ``test_dir``). Dict-доступ сохранён:
        ``result["model_path"]``, ``"predictions" in result``.
    """
    net = train(data=data, task=task, model=model, loss=loss,
                name=name, base_dir=base_dir, **overrides)
    net.fit(**(fit_kwargs or {}))

    result = RunResult(model_path=getattr(net, "model_path", None))
    if result.model_path is not None:
        model_dir = Path(os.fspath(result.model_path)).parent
        config_path = model_dir / "run_config.json"
        if config_path.exists():
            result.config_path = str(config_path)
        meta_path = model_dir / "run_metadata.json"
        if meta_path.exists():
            result.metadata_path = str(meta_path)
    if test_dir is not None:
        # Абсолютизируем относительно cwd до predict: у net.base_dir уже
        # runs/<name>, и относительный test_dir иначе уехал бы в runs/<name>/<test_dir>
        resolved_test = Path(os.fspath(test_dir)).resolve()
        result.predictions = net.predict(resolved_test, **(predict_kwargs or {}))
        result.has_predictions = True
    return result
