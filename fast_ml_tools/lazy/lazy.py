import os
from pathlib import Path

import torch
import numpy as np
import torch.nn as nn

from fast_ml_tools.engine import Engine
from fast_ml_tools.ml.metrics import get_segmentation_metrics
from fast_ml_tools.visualization import plot_epochs_data
from fast_ml_tools.ml.augmentations import (get_grayscale_imagenet_augmentation,
                                            get_imagenet_encoder_augmentation)
from fast_ml_tools.ml.utils import (get_device,
                                    get_model_in_channels,
                                    resolve_stride)
from fast_ml_tools.paths import PathArg, resolve_path, resolve_path_list
from albumentations import Normalize


def _norm_from_augmentation(augmentation):
    """Достаёт (mean, std) из A.Normalize в пайплайне аугментации; (None, None) если нет."""
    if augmentation is None:
        return None, None
    for t in getattr(augmentation, 'transforms', None) or []:
        if isinstance(t, Normalize):
            return list(t.mean), list(t.std)
    return None, None
from fast_ml_tools.data_module import SegmentationDataModule
from fast_ml_tools.registry import LOSS_REGISTRY, MODEL_REGISTRY, ModelContext
from fast_ml_tools.protocol import FastModel
# Встроенные модели/лоссы регистрируются в реестрах из api.py (единственная
# точка правды); legacy-словари MODEL_FACTORIES/LOSS_FACTORIES удалены.


def _check_augmentation_channels(val_augmentation, model_channels, model_name=None):
    """
    Ранняя ошибка, если аугментация даёт не столько же каналов, сколько ждёт модель.

    Прогоняет пробное изображение 8x8 RGB через валидационный пайплайн и
    сравнивает число каналов выхода с каналами модели. Превращает «непонятную»
    ошибку Conv2d в понятное сообщение с инструкцией. Нестандартные пайплайны
    (не A.Compose с image=...) не проверяются.
    """
    if model_channels is None or val_augmentation is None:
        return
    try:
        probe = val_augmentation(image=np.zeros((8, 8, 3), dtype=np.uint8))['image']
    except Exception:
        return
    if isinstance(probe, torch.Tensor):
        out_channels = probe.shape[0]
    elif isinstance(probe, np.ndarray) and probe.ndim == 3:
        out_channels = probe.shape[-1]
    else:
        return
    if out_channels != model_channels:
        raise ValueError(
            f"Модель '{model_name}' ожидает {model_channels} канал(ов), "
            f"но аугментация даёт {out_channels}. Передайте augmentation_fn, "
            f"совместимый с числом каналов модели (для 1-канальных моделей — "
            f"grayscale-пайплайн, например get_grayscale_imagenet_augmentation)."
        )


def resolve_augmentation(augmentation_fn, model_channels, verbose=False):
    """Выбирает пайплайн аугментаций под число каналов модели.

    1-канальные модели: датасет всегда отдаёт RGB, поэтому дефолтный пайплайн
    даёт 3-канальные тензоры, которые stem такой модели не примет. Автоматически
    переключаемся на grayscale-пайплайн (ToGray + Normalize с 1-канальными mean/std).
    """
    if model_channels == 1 and augmentation_fn is get_imagenet_encoder_augmentation:
        if verbose:
            print("Модель ожидает 1 канал — автоматически переключаюсь на "
                  "grayscale-пайплайн аугментаций")
        return get_grayscale_imagenet_augmentation
    return augmentation_fn


def identity_collate(my_batch):
    return my_batch


class LazyNet(FastModel):
    ''' Класс для быстрого обучения моделей бинарной сегментации и инференса.
    Работает со списками папок с изображениями и масками.

    Единый контракт всех задач (``FastModel``): ``config``/``save_config()``
    сериализуют запуск, ``predict()`` — алиас ``predict_folder()``.
    '''

    task = "segmentation"

    def __init__(
            self,
            model_name: str = None,
            model_path: PathArg = None,
            model=None,
            loss_name: str = None,
            loss_class: type[nn.Module] | None = None,
            augmentation_fn: callable = get_imagenet_encoder_augmentation,
            image_size: tuple = (512, 512),
            tile_size: int = None,
            tile_stride: int | float | None = None,
            tile_mode: str = "random",
            crops_per_page: int = 1,
            positive_crop_prob: float = 0.5,
            tile_pad_value: int = 0,
            tile_stitch_mode: str = "mean",
            train_img_dirs: list[PathArg] = None,
            train_mask_dirs: list[PathArg] = None,
            val_img_dirs: list[PathArg] = None,
            val_mask_dirs: list[PathArg] = None,
            mask_suffix: str | list[str] = "_mask",
            train_ratio: float = 0.8,
            train_val_seed: int = 42,
            early_stopping_threshold=10,
            epochs: int = 100,
            batch_size: int = 4,
            lr: float = 2.5e-4,
            lr_patience: int = 8,
            lr_factor: float = 0.2,
            weight_decay: float = 1e-4,
            verbose: bool = True,
            device_id: int = 0,
            num_workers: int = 0,
            classes: list = ['target_class'],
            metric_names: list = None,
            stratify_by_mask: bool = True,
            min_pixels_threshold: int = 10,
            positive_weight: float = 1.0,
            base_dir: PathArg = None
    ):
        ''' Класс для быстрого обучения моделей бинарной сегментации и инференса.
        Работает со списками папок с изображениями и масками.

        Все пути принимаются как ``str``, так и ``pathlib.Path``. Относительные
        пути резолвятся относительно ``base_dir`` (абсолютные — как есть),
        поэтому пользователь может писать::

            net = fml.train(base_dir="./runs", train_img_dirs=["imgs"], ...)
        '''
        self.device = get_device(device_id)
        self.verbose = verbose
        # Базовая папка для относительных путей; нормализация — внутри библиотеки
        self.base_dir = Path(os.fspath(base_dir)) if base_dir is not None else None
        self.model_path = resolve_path(model_path, self.base_dir)
        self.mask_suffix = mask_suffix
        self.model = None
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
        train_img_dirs = resolve_path_list(train_img_dirs, self.base_dir)
        train_mask_dirs = resolve_path_list(train_mask_dirs, self.base_dir)
        val_img_dirs = resolve_path_list(val_img_dirs, self.base_dir)
        val_mask_dirs = resolve_path_list(val_mask_dirs, self.base_dir)
        self.train_img_dirs = train_img_dirs
        self.train_mask_dirs = train_mask_dirs
        self.val_img_dirs = val_img_dirs
        self.val_mask_dirs = val_mask_dirs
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

        # Выбор пайплайна аугментаций под число каналов модели
        # (grayscale-костыль для 1-канальных моделей — в resolve_augmentation)
        model_channels = get_model_in_channels(self.model)
        aug_fn = resolve_augmentation(augmentation_fn, model_channels, self.verbose)
        self.augmentation_fn = aug_fn
        self.train_augmentation = aug_fn(phase='train', size=image_size)
        self.val_augmentation = aug_fn(phase='valid', size=image_size)
        # Нормализация для тайлового инференса: та же, что в val-аугментации обучения
        self._tiled_mean, self._tiled_std = _norm_from_augmentation(self.val_augmentation)
        _check_augmentation_channels(self.val_augmentation, model_channels,
                                     self.model_name or 'custom')

        # 2. Данные: датасеты и лоадеры — делегировано SegmentationDataModule
        # (train/val-сплит, взвешенный сэмплер, тайлинг — вся сборка внутри модуля)
        self.data = SegmentationDataModule(
            train_img_dirs=train_img_dirs,
            train_mask_dirs=train_mask_dirs,
            val_img_dirs=val_img_dirs,
            val_mask_dirs=val_mask_dirs,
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
        self.optimizer = None
        self.loss_fn = None
        self.scheduler = None
        self.trainer = None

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
            loss_name: str,
            loss_class: type[nn.Module] | None,
            early_stopping_threshold: int,
            metric_names: list = None
    ):
        """Вспомогательный метод для инициализации оптимизатора, scheduler и trainer"""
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
        path = self._resolve(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели не найден: {path}")

        # state_dict = torch.load(path, map_location=self.device)
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        print(f'Веса загружены из {path}')

    def export_to_onnx(
            self,
            onnx_path: PathArg = './lazy_data/models/model.onnx',
            input_shape: tuple = None,
            opset_version: int = 17,
            dynamic_axes: dict = None
    ):
        """
        Экспорт модели в ONNX формат.

        Args:
            onnx_path: Путь для сохранения ONNX модели
            input_shape: Форма входного тензора (batch, channels, height, width).
                По умолчанию выводится из self.image_size: (1, 3, H, W)
            opset_version: Версия ONNX opset
            dynamic_axes: Словарь для динамических осей (опционально)
        """
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Невозможно выполнить экспорт.")

        onnx_path = self._resolve(onnx_path)

        if input_shape is None:
            # Высоту/ширину берём из image_size, количество каналов по умолчанию 3
            input_shape = (1, 3, self.image_size[0], self.image_size[1])

        # Устанавливаем режим eval
        self.model.eval()

        # Создаем dummy input
        dummy_input = torch.randn(input_shape).to(self.device)

        # Определяем динамические оси (опционально)
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {},
                'output': {}
            }

        # Создаем директорию если нужно
        os.makedirs(os.path.dirname(onnx_path) or '.', exist_ok=True)

        # Экспортируем в ONNX с отключенным Dynamo
        torch.onnx.export(
            self.model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            verbose=False,
            dynamo=False
        )

        print(f"Модель успешно экспортирована в ONNX: {onnx_path}")
        return onnx_path

    def fit(
            self,
            save_model_path: PathArg = './lazy_data/models/best_model.pth',
            save_logs_path: PathArg = './lazy_data/logs/training_logs.json',
            save_checkpoint_path: PathArg = None,
            load_checkpoint_path: PathArg = None,
            auto_save_config: bool = True,
            auto_save_metadata: bool = True
    ):
        if self.trainer is None:
            raise RuntimeError(
                "Невозможно запустить fit(): не инициализирован Engine. "
                "Проверьте наличие model, train_img_dirs, train_mask_dirs и loss_name.")

        save_model_path = self._resolve(save_model_path)
        save_logs_path = self._resolve(save_logs_path)
        save_checkpoint_path = self._resolve(save_checkpoint_path)
        load_checkpoint_path = self._resolve(load_checkpoint_path)

        os.makedirs(os.path.dirname(save_model_path) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(save_logs_path) or '.', exist_ok=True)

        import time
        _t0 = time.monotonic()
        result = self.trainer.fit(
            epochs=self.epochs,
            save_path=save_model_path,
            log_path=save_logs_path,
            save_checkpoint_path=save_checkpoint_path,
            resume_from=load_checkpoint_path
        )
        duration_sec = time.monotonic() - _t0
        self.train_logs = result["train_logs"]

        self.model_path = save_model_path

        # Автосохранение конфига запуска рядом с весами (воспроизводимость):
        # позже fml.from_config("<dir>/run_config.json", model_path=save_model_path)
        if auto_save_config:
            try:
                config_path = os.path.join(os.path.dirname(save_model_path) or '.',
                                           'run_config.json')
                # save_model_path уже нормализован относительно base_dir —
                # пишем напрямую, без повторного resolve (иначе двойная вложенность)
                self.config.save(config_path)
            except Exception as e:
                if self.verbose:
                    print(f"Не удалось сохранить конфиг запуска: {e}")

        # Автосохранение метаданных обучения рядом с весами (аудит запуска):
        # итог — best loss, метрики, длительность, версии, git-коммит
        if auto_save_metadata:
            try:
                from fast_ml_tools.run_meta import (METADATA_FILENAME,
                                                    save_run_metadata)
                meta_path = os.path.join(os.path.dirname(save_model_path) or '.',
                                         METADATA_FILENAME)
                save_run_metadata(self, meta_path, duration_sec=duration_sec)
            except Exception as e:
                if self.verbose:
                    print(f"Не удалось сохранить метаданные обучения: {e}")

    def _config_params(self) -> dict:
        """Сериализуемые параметры запуска (единый контракт FastModel)."""
        from fast_ml_tools.config import _CONFIG_FIELDS
        return {name: getattr(self, name)
                for name in _CONFIG_FIELDS if hasattr(self, name)}

    def predict(self,
                input_dir: PathArg,
                output_dir: PathArg = './lazy_data/predictions/',
                **kwargs):
        """Единый контракт FastModel: алиас ``predict_folder``."""
        return self.predict_folder(input_dir, output_dir=output_dir, **kwargs)

    def fit_with_optuna(
            self,
            trial,
            save_dir: PathArg = './optuna_trials',
            epochs: int = None,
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

        save_dir = self._resolve(save_dir)
        # Создаем директорию для trial
        trial_dir = os.path.join(save_dir, f'trial_{trial.number}')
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
            logs_path: PathArg = None,
            show_metrics: bool = True,
            metric_names: list[str] = None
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

    # ------------------------------------------------------------------ инференс
    # Вся логика инференса вынесена в SegmentationPredictor (fast_ml_tools/inference.py);
    # методы ниже — совместимая обёртка над ним (сигнатуры сохранены).

    @property
    def predictor(self):
        """Ленивый предиктор сегментации на основе текущей модели и настроек тайлинга."""
        from fast_ml_tools.inference import SegmentationPredictor
        if self._predictor is None:
            self._predictor = SegmentationPredictor(
                model=self.model,
                device=self.device,
                val_augmentation=self.val_augmentation,
                tile_size=self.tile_size,
                tile_stride=self.tile_stride,
                tile_pad_value=self.tile_pad_value,
                tile_stitch_mode=self.tile_stitch_mode,
                tiled_mean=self._tiled_mean,
                tiled_std=self._tiled_std,
            )
        return self._predictor

    def _predict_mask(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            return_probabilities: bool = False,
            class_idx: int = 0,
            use_tiling: bool = None
    ):
        """(совместимость) → SegmentationPredictor.predict_array.

        Returns:
            tuple: (binary_mask, prob_map_resized | None, original_size)
        """
        return self.predictor.predict_array(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=return_probabilities,
            class_idx=class_idx,
            use_tiling=use_tiling,
        )

    def predict_single(
            self,
            image_path: PathArg,
            threshold: float = 0.5,
            visualize: bool = True,
            save_concat_path: PathArg = None,
            save_mask_path: PathArg = None,
            save_overlay_path: PathArg = None,
            overlay_color: tuple[int] = (0, 255, 0),
            overlay_strength: float = 0.5,
            use_tiling: bool = None,
            return_probabilities: bool = False
    ):
        """Предсказание для одного изображения (делегирование предиктору)."""
        return self.predictor.predict_path(
            image_path=self._resolve(image_path),
            threshold=threshold,
            visualize=visualize,
            save_concat_path=self._resolve(save_concat_path),
            save_mask_path=self._resolve(save_mask_path),
            save_overlay_path=self._resolve(save_overlay_path),
            overlay_color=overlay_color,
            overlay_strength=overlay_strength,
            use_tiling=use_tiling,
            return_probabilities=return_probabilities,
        )

    def predict_image(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            use_tiling: bool = None,
            return_probabilities: bool = False
    ):
        """Предсказание для numpy array изображения (делегирование предиктору)."""
        binary_mask, prob_map, _ = self.predictor.predict_array(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=True,
            use_tiling=use_tiling,
        )
        if return_probabilities:
            return binary_mask, prob_map
        return binary_mask
    def predict_folder(
            self,
            input_dir: PathArg,
            output_dir: PathArg = './lazy_data/predictions/',
            threshold: float = 0.5,
            save_masks: bool = True,
            save_concat: bool = True,
            save_overlay: bool = True,
            batch_size: int = 50,
            num_workers: int = 2,
            save_workers: int = 4,
            mask_suffix: str = '_mask',
            viz_suffix: str = '_viz',
            overlay_suffix: str = '_overlay',
            overlay_color: tuple[int] = (0, 255, 0),
            overlay_strength: float = 0.5,
            use_tiling: bool = None,
    ):
        """Пакетный инференс папки (делегирование предиктору)."""
        return self.predictor.predict_folder(
            input_dir=self._resolve(input_dir),
            output_dir=self._resolve(output_dir),
            threshold=threshold,
            save_masks=save_masks,
            save_concat=save_concat,
            save_overlay=save_overlay,
            batch_size=batch_size,
            num_workers=num_workers,
            save_workers=save_workers,
            mask_suffix=mask_suffix,
            viz_suffix=viz_suffix,
            overlay_suffix=overlay_suffix,
            overlay_color=overlay_color,
            overlay_strength=overlay_strength,
            use_tiling=use_tiling,
        )

    def visualize_heatmap_contours(
            self,
            image_path: PathArg,
            min_threshold: float = 1e-5,
            save_path: PathArg = None,
            is_show: bool = True,
            class_idx: int = 0
    ):
        """Визуализация контуров и диапазонов активации (делегирование предиктору)."""
        return self.predictor.visualize_path(
            image_path=self._resolve(image_path),
            min_threshold=min_threshold,
            save_path=self._resolve(save_path),
            is_show=is_show,
            class_idx=class_idx,
        )

    def visualize_folder_heatmaps(
            self,
            input_dir: PathArg,
            output_dir: PathArg = './lazy_data/heatmap_viz/',
            min_threshold: float = 1e-5,
            class_idx: int = 0,
            save_contours_only: bool = False
    ):
        """Пакетная визуализация тепловых карт (делегирование предиктору).

        save_contours_only — исторический параметр, больше не используется.
        """
        return self.predictor.visualize_folder(
            input_dir=self._resolve(input_dir),
            output_dir=self._resolve(output_dir),
            min_threshold=min_threshold,
            class_idx=class_idx,
        )


# Современное имя задачи-сегментации (историческое LazyNet сохранено как alias
# для обратной совместимости — старый код продолжает работать без изменений)
SegmentationNet = LazyNet
