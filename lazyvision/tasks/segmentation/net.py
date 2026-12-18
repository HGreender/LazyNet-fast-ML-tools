"""SegmentationNet — обёртка задачи сегментации: модель + данные + Engine.

После декомпозиции модуль содержит только сборку и жизненный цикл запуска
(конструктор, fit/fit_with_optuna, загрузка весов, логи). Вспомогательная
логика вынесена в связные подмодули пакета ``tasks/segmentation/``:

- ``augmentations.py`` — подбор пайплайнов аугментаций;
- ``onnx.py`` — ``OnnxExportMixin`` (экспорт в ONNX);
- ``inference_mixin.py`` — ``InferenceMixin`` (predict/visualize-делегаты).
"""
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from lazyvision.config import _CONFIG_FIELDS, SegmentationConfig, segmentation_defaults
from lazyvision.data_module import SegmentationDataModule
from lazyvision.engine import Engine, safe_torch_load
from lazyvision.ml.augmentations import get_imagenet_encoder_augmentation
from lazyvision.ml.metrics import get_segmentation_metrics
from lazyvision.ml.utils import get_device, get_model_in_channels, resolve_stride
from lazyvision.paths import PathArg, resolve_path, resolve_path_list
from lazyvision.protocol import FastModel
from lazyvision.registry import LOSS_REGISTRY, MODEL_REGISTRY, ModelContext
from lazyvision.tasks.segmentation.augmentations import build_augmentations
from lazyvision.tasks.segmentation.inference_mixin import InferenceMixin
from lazyvision.tasks.segmentation.onnx import OnnxExportMixin
from lazyvision.visualization import plot_epochs_data

# Дефолты параметров запуска — выводятся из SegmentationConfig
# (единственный источник правды: дефолты конструктора не дублируются вручную)
_CFG_DEFAULTS = segmentation_defaults()



class SegmentationNet(OnnxExportMixin, InferenceMixin, FastModel):
    ''' Класс для быстрого обучения моделей бинарной сегментации и инференса.
    Работает со списками папок с изображениями и масками.

    Единый контракт всех задач (``FastModel``): ``config``/``save_config()``
    сериализуют запуск, ``predict()`` — алиас ``predict_folder()``.
    '''

    task = "segmentation"

    def __init__(
            self,
            # Дефолты параметров запуска выводятся из SegmentationConfig
            # (единственный источник правды; вручную дефолты не дублируются)
            model_name: str | None = _CFG_DEFAULTS["model_name"],
            model_path: PathArg = _CFG_DEFAULTS["model_path"],
            model=None,
            loss_name: str | None = _CFG_DEFAULTS["loss_name"],
            loss_class: type[nn.Module] | None = None,
            augmentation_fn: Callable[..., Any] = get_imagenet_encoder_augmentation,
            image_size: tuple = _CFG_DEFAULTS["image_size"],
            tile_size: int = _CFG_DEFAULTS["tile_size"],
            tile_stride: int | float | None = _CFG_DEFAULTS["tile_stride"],
            tile_mode: str = _CFG_DEFAULTS["tile_mode"],
            crops_per_page: int = _CFG_DEFAULTS["crops_per_page"],
            positive_crop_prob: float = _CFG_DEFAULTS["positive_crop_prob"],
            tile_pad_value: int = _CFG_DEFAULTS["tile_pad_value"],
            tile_stitch_mode: str = _CFG_DEFAULTS["tile_stitch_mode"],
            train_img_dirs: list[PathArg] = _CFG_DEFAULTS["train_img_dirs"],
            train_mask_dirs: list[PathArg] = _CFG_DEFAULTS["train_mask_dirs"],
            val_img_dirs: list[PathArg] = _CFG_DEFAULTS["val_img_dirs"],
            val_mask_dirs: list[PathArg] = _CFG_DEFAULTS["val_mask_dirs"],
            mask_suffix: str | list[str] = _CFG_DEFAULTS["mask_suffix"],
            coco_ann_file: PathArg | None = _CFG_DEFAULTS["coco_ann_file"],
            coco_image_dir: PathArg | None = _CFG_DEFAULTS["coco_image_dir"],
            coco_categories: list[str | int] | None = _CFG_DEFAULTS["coco_categories"],
            coco_masks_dir: PathArg | None = _CFG_DEFAULTS["coco_masks_dir"],
            train_ratio: float = _CFG_DEFAULTS["train_ratio"],
            train_val_seed: int = _CFG_DEFAULTS["train_val_seed"],
            early_stopping_threshold=_CFG_DEFAULTS["early_stopping_threshold"],
            epochs: int = _CFG_DEFAULTS["epochs"],
            batch_size: int = _CFG_DEFAULTS["batch_size"],
            lr: float = _CFG_DEFAULTS["lr"],
            lr_patience: int = _CFG_DEFAULTS["lr_patience"],
            lr_factor: float = _CFG_DEFAULTS["lr_factor"],
            weight_decay: float = _CFG_DEFAULTS["weight_decay"],
            verbose: bool = True,
            device_id: int = _CFG_DEFAULTS["device_id"],
            num_workers: int = _CFG_DEFAULTS["num_workers"],
            # classes: мутабельный дефолт — None в сигнатуре, внутри конструктора
            # резолвится в копию дефолта из SegmentationConfig (общий список
            # между экземплярами не создаётся)
            classes: list[str] | None = None,
            metric_names: list[str] | None = _CFG_DEFAULTS["metric_names"],
            stratify_by_mask: bool = _CFG_DEFAULTS["stratify_by_mask"],
            min_pixels_threshold: int = _CFG_DEFAULTS["min_pixels_threshold"],
            positive_weight: float = _CFG_DEFAULTS["positive_weight"],
            base_dir: PathArg | None = None
    ):
        ''' Класс для быстрого обучения моделей бинарной сегментации и инференса.
        Работает со списками папок с изображениями и масками.

        Все пути принимаются как ``str``, так и ``pathlib.Path``. Относительные
        пути резолвятся относительно ``base_dir`` (абсолютные — как есть),
        поэтому пользователь может писать::

            net = lv.train(base_dir="./runs", train_img_dirs=["imgs"], ...)

        Данные можно задать и COCO-аннотациями — JSON рендерится в бинарные
        маски, после чего запуск идентичен парам img/mask::

            net = lv.train(task="segmentation", model="efficientnetb4_unet",
                           coco_ann_file="data/_annotations.coco.json",
                           coco_categories=["dot"])   # имена или id категорий
        '''
        # classes: дефолт — из SegmentationConfig, с копированием
        # (мутабельный дефолт не должен разделяться между экземплярами)
        classes = list(_CFG_DEFAULTS["classes"]) if classes is None else classes
        self.device = get_device(device_id)
        self.verbose = verbose
        # Базовая папка для относительных путей; нормализация — внутри библиотеки
        self.base_dir = Path(os.fspath(base_dir)) if base_dir is not None else None

        # COCO: JSON-аннотации → бинарные маски; после конвертации запуск
        # работает как обычные пары img/mask (папки + суффикс "_mask")
        self.coco_ann_file = resolve_path(coco_ann_file, self.base_dir)
        self.coco_image_dir = resolve_path(coco_image_dir, self.base_dir)
        self.coco_categories = list(coco_categories) if coco_categories is not None else None
        self.coco_masks_dir = resolve_path(coco_masks_dir, self.base_dir)
        if self.coco_ann_file is not None:
            if train_img_dirs or train_mask_dirs:
                raise ValueError(
                    "coco_ann_file несовместим с train_img_dirs/train_mask_dirs: "
                    "при COCO обучающие пары строятся из аннотаций")
            coco_img_dirs, coco_mask_dirs, mask_suffix = self._convert_coco(self.coco_ann_file)
            train_img_dirs = coco_img_dirs
            train_mask_dirs = coco_mask_dirs

        self.model_path = resolve_path(model_path, self.base_dir)
        self.mask_suffix = mask_suffix
        self.model: nn.Module | None = None
        self.num_workers = num_workers

        # Сохраняем параметры для сериализуемого конфига (save_config/from_config)
        self.model_name = model_name
        self.loss_name = loss_name
        self.device_id = device_id
        self.lr = lr
        self.weight_decay = weight_decay
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.early_stopping_threshold = early_stopping_threshold
        self.batch_size = batch_size
        # Папки с данными нормализуются один раз и используются и ниже (создание
        # датасетов), и в self.* (сериализуемый конфиг)
        self.train_img_dirs = resolve_path_list(train_img_dirs, self.base_dir)
        self.train_mask_dirs = resolve_path_list(train_mask_dirs, self.base_dir)
        self.val_img_dirs = resolve_path_list(val_img_dirs, self.base_dir)
        self.val_mask_dirs = resolve_path_list(val_mask_dirs, self.base_dir)
        self.train_ratio = train_ratio
        self.train_val_seed = train_val_seed

        # Параметры балансировки
        self.stratify_by_mask = stratify_by_mask
        self.min_pixels_threshold = min_pixels_threshold
        self.positive_weight = positive_weight
        if model is not None:
            self.model = model
        elif model_name is not None:
            # Реестр — единственная точка правды и точка расширения для кастомных моделей.
            # create() адаптируется к контракту фабрики: factory(ctx) — новый стиль,
            # factory(classes, activation) — legacy (classes передаётся списком имён).
            if model_name in MODEL_REGISTRY:
                n_classes = len(classes) if isinstance(classes, (list, tuple)) else classes
                ctx = ModelContext(n_classes=n_classes)
                self.model = MODEL_REGISTRY.create(model_name, ctx=ctx, classes=classes)
            else:
                raise ValueError(f"Неизвестная модель: {model_name}. Доступны: {self.available_models}")

        if self.model is not None:
            if model_path:
                self.load_weights(model_path)

        self.epochs = epochs
        self.metric_names = metric_names
        # classes: атрибут сохраняется — поле схемы конфига (раньше не сохранялось
        # и молча выпадало из сериализуемого конфига _config_params)
        self.classes = classes

        # Аугментации нужны всегда
        self.image_size = image_size
        # Тайлинг: обучение и инференс по перекрывающимся тайлам в нативном масштабе
        self.tile_size = tile_size
        self.tile_stride = resolve_stride(tile_size, tile_stride) if tile_size is not None else None
        self.tile_mode = tile_mode
        self.crops_per_page = crops_per_page
        self.positive_crop_prob = positive_crop_prob
        # Тайловой инференс: чем дополняются края тайлов (0 — чёрный,
        # 255 — белый, например, для фона манги) и как объединяются
        # вероятности в зонах перекрытия ("mean" — усреднение, "max" — максимум)
        if tile_stitch_mode not in ("mean", "max"):
            raise ValueError(f"tile_stitch_mode должен быть 'mean' или 'max', получен {tile_stitch_mode}")
        self.tile_pad_value = tile_pad_value
        self.tile_stitch_mode = tile_stitch_mode

        # Выбор пайплайна аугментаций под число каналов модели + проверка каналов
        # (grayscale-адаптация для 1-канальных моделей — в lazy/augmentations.py)
        model_channels = get_model_in_channels(self.model)
        (self.augmentation_fn, self.train_augmentation, self.val_augmentation,
         (self._tiled_mean, self._tiled_std)) = build_augmentations(
            augmentation_fn, model_channels, image_size,
            model_name=self.model_name or 'custom', verbose=self.verbose)

        # 2. Данные: датасеты и лоадеры — делегировано SegmentationDataModule
        # (train/val-сплит, взвешенный сэмплер, тайлинг — вся сборка внутри модуля)
        self.data = SegmentationDataModule(
            train_img_dirs=self.train_img_dirs,
            train_mask_dirs=self.train_mask_dirs,
            val_img_dirs=self.val_img_dirs,
            val_mask_dirs=self.val_mask_dirs,
            mask_suffix=self.mask_suffix,
            train_ratio=train_ratio,
            seed=train_val_seed,
            train_augmentation=self.train_augmentation,
            val_augmentation=self.val_augmentation,
            tile_size=self.tile_size,
            tile_stride=self.tile_stride,
            tile_mode=self.tile_mode,
            crops_per_page=self.crops_per_page,
            positive_crop_prob=self.positive_crop_prob,
            stratify_by_mask=self.stratify_by_mask,
            min_pixels_threshold=self.min_pixels_threshold,
            positive_weight=self.positive_weight,
            batch_size=batch_size,
            num_workers=self.num_workers,
        )

        # 3. Оптимизатор, Лосс и Трейнер
        self.optimizer: torch.optim.Optimizer | None = None
        self.loss_fn: nn.Module | None = None
        self.scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
        self.trainer: Engine | None = None

        # Трейнер создаем только если есть модель, данные и лосс
        if self.model is not None and self.train_loader and (loss_name or loss_class):
            self._init_optimizer_scheduler_trainer(
                lr=lr,
                weight_decay=weight_decay,
                lr_patience=lr_patience,
                lr_factor=lr_factor,
                loss_name=loss_name,
                loss_class=loss_class,
                early_stopping_threshold=early_stopping_threshold,
                metric_names=metric_names
            )

        self.train_logs = None
        self._predictor = None

    @classmethod
    def from_config(cls, config: SegmentationConfig | dict, **overrides):
        """Конструирует ``SegmentationNet`` из ``SegmentationConfig`` (или dict).

        Явные параметры в ``overrides`` приоритетнее конфига:

            cfg = SegmentationConfig(model_name="efficientnetb4_unet", epochs=50)
            net = SegmentationNet.from_config(cfg, train_img_dirs=["imgs"])

        Args:
            config: ``SegmentationConfig`` либо dict с его полями.
            **overrides: параметры конструктора поверх конфига (в том числе
                не входящие в схему: ``verbose``, ``base_dir``, ``model``, ...).
        """
        params = config.to_kwargs() if isinstance(config, SegmentationConfig) else dict(config)
        unknown = set(params) - set(_CONFIG_FIELDS)
        if unknown:
            raise ValueError(
                f"Неизвестные поля конфига сегментации: {sorted(unknown)}. "
                f"Допустимые поля: {sorted(_CONFIG_FIELDS)}")
        params.update(overrides)
        return cls(**params)

    def _convert_coco(self, ann_file: PathArg) -> tuple[list[PathArg], list[PathArg], str]:
        """Рендерит COCO-аннотации в бинарные маски (ленивый импорт конвертера).

        Returns:
            (папки_изображений, папка_масок, суффикс_масок) — данные для
            обычного img/mask-пайплайна (DataModule, collect_pairs и т.д.).
        """
        from lazyvision.ml.datasets.coco import MASK_SUFFIX, coco_to_mask_pairs

        _, stats = coco_to_mask_pairs(
            ann_file,
            image_dir=self.coco_image_dir,
            output_dir=self.coco_masks_dir,
            categories=self.coco_categories,
        )
        img_dirs: list[PathArg] = [Path(p) for p in stats["image_dirs"]]
        mask_dirs: list[PathArg] = [Path(stats["masks_dir"])]
        logger.info(f"COCO: обучение по {len(img_dirs)} папке(ам) изображений, "
                    f"маски в {stats['masks_dir']}")
        return img_dirs, mask_dirs, MASK_SUFFIX

    # -- доступ к данным: делегировано SegmentationDataModule (self.data) --
    # атрибуты сохранены для обратной совместимости (тесты, внешний код)

    @property
    def train_loader(self):
        return self.data.train_loader

    @property
    def val_loader(self):
        return self.data.val_loader

    @property
    def train_dataset(self):
        return self.data.train_dataset

    @property
    def val_dataset(self):
        return self.data.val_dataset

    def _init_optimizer_scheduler_trainer(
            self,
            lr: float,
            weight_decay: float,
            lr_patience: int,
            lr_factor: float,
            loss_name: str | None,
            loss_class: type[nn.Module] | None,
            early_stopping_threshold: int,
            metric_names: list[str] | None = None
    ):
        """Вспомогательный метод для инициализации оптимизатора, scheduler и trainer"""
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Невозможно создать оптимизатор.")
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        if loss_class is not None:
            self.loss_fn = loss_class()
        elif loss_name is not None:
            # Реестр — единственная точка правды и точка расширения для кастомных лоссов
            if loss_name in LOSS_REGISTRY:
                self.loss_fn = LOSS_REGISTRY.create(loss_name)
            else:
                raise ValueError(f"Указан неверный loss_name: {loss_name}. Доступны: {self.available_losses}")
        else:
            raise ValueError("Необходимо указать либо loss_name, либо loss_class")

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=lr_factor,
            patience=lr_patience
        )

        metrics = get_segmentation_metrics(metric_names)

        self.trainer = Engine(
            model=self.model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            optimizer=self.optimizer,
            loss_fn=self.loss_fn,
            early_stopping_threshold=early_stopping_threshold,
            metrics=metrics,
            scheduler=self.scheduler,
            device=self.device,
            verbose=self.verbose,
        )

    @property
    def available_models(self) -> list[str]:
        return sorted(MODEL_REGISTRY.available())

    @property
    def available_losses(self) -> list[str]:
        return sorted(LOSS_REGISTRY.available())

    def load_weights(self, path: PathArg):
        """Загрузка весов модели"""
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Укажите model_name или передайте объект model.")
        resolved = self._resolve(path)
        if resolved is None:
            raise ValueError("load_weights: путь не задан")
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Файл модели не найден: {resolved}")

        state_dict = safe_torch_load(resolved, self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
    def fit(
            self,
            save_model_path: PathArg = './fml_data/models/best_model.pth',
            save_logs_path: PathArg = './fml_data/logs/training_logs.json',
            save_checkpoint_path: PathArg | None = None,
            load_checkpoint_path: PathArg | None = None,
            auto_save_config: bool = True,
            auto_save_metadata: bool = True
    ):
        if self.trainer is None:
            raise RuntimeError(
                "Невозможно запустить fit(): не инициализирован Engine. "
                "Проверьте наличие model, train_img_dirs, train_mask_dirs и loss_name.")

        resolved_model_path = self._resolve(save_model_path)
        resolved_logs_path = self._resolve(save_logs_path)
        resolved_checkpoint_path = self._resolve(save_checkpoint_path)
        resolved_load_path = self._resolve(load_checkpoint_path)
        if resolved_model_path is None or resolved_logs_path is None:
            raise ValueError("fit: пути для сохранения модели/логов не заданы")

        os.makedirs(os.path.dirname(resolved_model_path) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(resolved_logs_path) or '.', exist_ok=True)

        import time
        _t0 = time.monotonic()
        result = self.trainer.fit(
            epochs=self.epochs,
            save_path=resolved_model_path,
            log_path=resolved_logs_path,
            save_checkpoint_path=resolved_checkpoint_path,
            resume_from=resolved_load_path
        )
        duration_sec = time.monotonic() - _t0
        self.train_logs = result["train_logs"]

        self.model_path = resolved_model_path

        # Автосохранение конфига запуска рядом с весами (воспроизводимость):
        # позже lv.from_config("<dir>/run_config.json", model_path=save_model_path)
        if auto_save_config:
            try:
                config_path = os.path.join(os.path.dirname(resolved_model_path) or '.',
                                           'run_config.json')
                # путь уже нормализован относительно base_dir —
                # пишем напрямую, без повторного resolve (иначе двойная вложенность)
                self.config.save(config_path)
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Не удалось сохранить конфиг запуска: {e}")

        # Автосохранение метаданных обучения рядом с весами (аудит запуска):
        # итог — best loss, метрики, длительность, версии, git-коммит
        if auto_save_metadata:
            try:
                from lazyvision.run_meta import METADATA_FILENAME, save_run_metadata
                meta_path = os.path.join(os.path.dirname(resolved_model_path) or '.',
                                         METADATA_FILENAME)
                save_run_metadata(self, meta_path, duration_sec=duration_sec)
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Не удалось сохранить метаданные обучения: {e}")

    def _config_params(self) -> dict:
        """Сериализуемые параметры запуска (единый контракт FastModel)."""
        return {name: getattr(self, name)
                for name in _CONFIG_FIELDS if hasattr(self, name)}

    # predict() наследуется от FastModel: базовый класс делегирует
    # в predict_folder() (см. lazyvision/protocol.py)

    def fit_with_optuna(
            self,
            trial,
            save_dir: PathArg = './optuna_trials',
            epochs: int | None = None,
            use_checkpoints: bool | None = None
    ):
        """
        Метод для обучения с поддержкой Optuna pruning.
        Возвращает лучший val_loss для минимизации.
        """
        if self.trainer is None:
            raise RuntimeError(
                "Невозможно запустить fit_with_optuna(): не инициализирован Engine."
            )

        resolved_save_dir = self._resolve(save_dir)
        if resolved_save_dir is None:
            raise ValueError("fit_with_optuna: save_dir не задан")
        # Создаем директорию для trial
        trial_dir = os.path.join(resolved_save_dir, f'trial_{trial.number}')
        os.makedirs(trial_dir, exist_ok=True)

        save_model_path = os.path.join(trial_dir, 'best_model.pth')
        save_logs_path = os.path.join(trial_dir, 'logs.json')
        save_checkpoint_path = os.path.join(trial_dir, 'checkpoint.pth') if use_checkpoints else None

        # Обучаем с передачей trial для pruning
        result = self.trainer.fit(
            epochs=epochs or self.epochs,
            save_path=save_model_path,
            log_path=save_logs_path,
            save_checkpoint_path=save_checkpoint_path,
            optuna_trial=trial
        )
        self.train_logs = result["train_logs"]

        # --- ИЗВЛЕЧЕНИЕ ЛУЧШЕГО VAL LOSS ---
        best_val_loss = float('inf')

        if self.train_logs and hasattr(self.train_logs, 'val_losses'):
            # self.train_logs.val_losses - это список чисел (float)
            if self.train_logs.val_losses:
                best_val_loss = min(self.train_logs.val_losses)

        return best_val_loss

    def draw_logs(
            self,
            logs_path: PathArg | None = None,
            show_metrics: bool = True,
            metric_names: list[str] | None = None
    ):
        if metric_names is None:
            metric_names = self.metric_names

        logs_path = self._resolve(logs_path)
        if self.train_logs is not None or logs_path:
            plot_epochs_data(
                self.train_logs,
                logs_path=logs_path,
                show_metrics=show_metrics,
                metric_names=metric_names
            )
        else:
            raise FileNotFoundError(f"Файл модели не найден: {logs_path}")
