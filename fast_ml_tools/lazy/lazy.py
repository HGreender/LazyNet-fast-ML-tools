import os
import gc
from tqdm import tqdm
import cv2
import torch
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from concurrent.futures import ThreadPoolExecutor

from fast_ml_tools.ml.trainer import Trainer
from fast_ml_tools.ml.metrics import get_segmentation_metrics
from fast_ml_tools.visualization import (plot_epochs_data, 
                                         show_segmentation, 
                                         create_overlay_cv2)
from fast_ml_tools.ml.augmentations import get_imagenet_encoder_augmentation
from fast_ml_tools.ml.utils import (preprocess_image_array_for_model,
                                    postprocess_prediction,
                                    get_device,
                                    resolve_stride,
                                    tiled_predict_probs)
from albumentations import Normalize


def _norm_from_augmentation(augmentation):
    """Достаёт (mean, std) из A.Normalize в пайплайне аугментации; (None, None) если нет."""
    if augmentation is None:
        return None, None
    for t in getattr(augmentation, 'transforms', None) or []:
        if isinstance(t, Normalize):
            return list(t.mean), list(t.std)
    return None, None
from fast_ml_tools.ml.models import (efficientnetb4_unet,
                                     efficientnetb4_unet_1_channel,
                                     efficientnetb4_unetpp,
                                     efficientnetb4_unetpp_1_channel)
from fast_ml_tools.ml.losses import (DiceBCELoss,
                                     FocalLoss,
                                     DiceFocalLoss,
                                     IoUFocalLoss,
                                     LovaszBCELoss)
from fast_ml_tools.ml.datasets import (create_train_val_datasets_from_multiple_dirs,
                                       InferenceDataset,
                                       MultiDirsDataset,
                                       create_weighted_sampler)
from fast_ml_tools.registry import LOSS_REGISTRY, MODEL_REGISTRY

MODEL_FACTORIES = {
    'efficientnetb4_unet': efficientnetb4_unet,
    'efficientnetb4_unet_1ch': efficientnetb4_unet_1_channel,
    'efficientnetb4_unet++': efficientnetb4_unetpp,
    'efficientnetb4_unet++_1ch': efficientnetb4_unetpp_1_channel,
}

LOSS_FACTORIES = {
    'focal': FocalLoss,
    'dice_bce': DiceBCELoss,
    'dice_focal': DiceFocalLoss,
    'iou_focal': IoUFocalLoss,
    'lovasz_bce': LovaszBCELoss,
}


def identity_collate(my_batch):
    return my_batch


class LazyNet:
    ''' Класс для быстрого обучения моделей бинарной сегментации и инференса.
    Работает со списками папок с изображениями и масками.
    '''

    def __init__(
            self,
            model_name: str = None,
            model_path: str = None,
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
            train_img_dirs: list[str] = None,
            train_mask_dirs: list[str] = None,
            val_img_dirs: list[str] = None,
            val_mask_dirs: list[str] = None,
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
            positive_weight: float = 1.0
    ):
        self.device = get_device(device_id)
        self.verbose = verbose
        self.model_path = model_path
        self.mask_suffix = mask_suffix
        self.model = None
        self.num_workers = num_workers

        # Параметры балансировки
        self.stratify_by_mask = stratify_by_mask
        self.min_pixels_threshold = min_pixels_threshold
        self.positive_weight = positive_weight

        if model is not None:
            self.model = model
        elif model_name is not None:
            # Сначала legacy-словарь, затем реестр (точка расширения для кастомных моделей)
            if model_name in MODEL_FACTORIES:
                self.model = MODEL_FACTORIES[model_name](classes=classes)
            elif model_name in MODEL_REGISTRY:
                self.model = MODEL_REGISTRY.get(model_name)(classes=classes)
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
        aug_fn = augmentation_fn
        self.train_augmentation = aug_fn(phase='train', size=image_size)
        self.val_augmentation = aug_fn(phase='valid', size=image_size)
        # Нормализация для тайлового инференса: та же, что в val-аугментации обучения
        self._tiled_mean, self._tiled_std = _norm_from_augmentation(self.val_augmentation)

        # 2. Датасеты и Лоадеры
        self.train_loader = None
        self.val_loader = None
        self.train_dataset = None
        self.val_dataset = None

        if train_img_dirs and train_mask_dirs:
            if len(train_img_dirs) != len(train_mask_dirs):
                raise ValueError("Количество папок с изображениями и масками для обучения должно совпадать.")

            if val_img_dirs is None or val_mask_dirs is None:
                self.train_dataset, self.val_dataset = create_train_val_datasets_from_multiple_dirs(
                    img_dirs=train_img_dirs,
                    mask_dirs=train_mask_dirs,
                    train_ratio=train_ratio,
                    seed=train_val_seed,
                    train_augmentation=self.train_augmentation,
                    val_augmentation=self.val_augmentation,
                    mask_suffix=self.mask_suffix,
                    stratify_by_mask=self.stratify_by_mask,
                    min_pixels_threshold=self.min_pixels_threshold,
                    tile_size=self.tile_size,
                    tile_stride=self.tile_stride,
                    tile_mode=self.tile_mode,
                    crops_per_page=self.crops_per_page,
                    positive_crop_prob=self.positive_crop_prob
                )
            else:
                if len(val_img_dirs) != len(val_mask_dirs):
                    raise ValueError("Количество папок с изображениями и масками для валидации должно совпадать.")

                self.train_dataset = MultiDirsDataset(
                    img_dirs=train_img_dirs,
                    mask_dirs=train_mask_dirs,
                    augmentation=self.train_augmentation,
                    mask_suffix=self.mask_suffix,
                    tile_size=self.tile_size,
                    tile_stride=self.tile_stride,
                    tile_mode=self.tile_mode,
                    crops_per_page=self.crops_per_page,
                    positive_crop_prob=self.positive_crop_prob
                )
                self.val_dataset = MultiDirsDataset(
                    img_dirs=val_img_dirs,
                    mask_dirs=val_mask_dirs,
                    augmentation=self.val_augmentation,
                    mask_suffix=self.mask_suffix,
                    tile_size=self.tile_size,
                    tile_stride=self.tile_stride,
                    tile_mode=self.tile_mode,
                    crops_per_page=self.crops_per_page,
                    positive_crop_prob=self.positive_crop_prob
                )

            if self.train_dataset:
                # use_sampler = self.stratify_by_mask and isinstance(self.train_dataset, type(self.val_dataset))

                if isinstance(self.train_dataset, type(self.val_dataset)) and hasattr(self.train_dataset, 'samples'):
                    sampler = create_weighted_sampler(
                        self.train_dataset,
                        min_pixels_threshold=self.min_pixels_threshold,
                        positive_weight=self.positive_weight
                    )

                    self.train_loader = DataLoader(
                        self.train_dataset,
                        batch_size=batch_size,
                        sampler=sampler,  # Используем sampler вместо shuffle
                        num_workers=self.num_workers,
                        pin_memory=True
                    )
                else:
                    # Если используются разные классы датасетов или sampler не применим, используем обычный shuffle
                    self.train_loader = DataLoader(
                        self.train_dataset,
                        batch_size=batch_size,
                        shuffle=True,
                        num_workers=self.num_workers,
                        pin_memory=True
                    )

            if self.val_dataset:
                self.val_loader = DataLoader(
                    self.val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=self.num_workers,
                    pin_memory=True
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
            # Сначала legacy-словарь, затем реестр (точка расширения для кастомных лоссов)
            if loss_name in LOSS_FACTORIES:
                self.loss_fn = LOSS_FACTORIES[loss_name]()
            elif loss_name in LOSS_REGISTRY:
                self.loss_fn = LOSS_REGISTRY.get(loss_name)()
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

        self.trainer = Trainer(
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
        return sorted(set(MODEL_FACTORIES) | set(MODEL_REGISTRY.available()))

    @property
    def available_losses(self) -> list[str]:
        return sorted(set(LOSS_FACTORIES) | set(LOSS_REGISTRY.available()))

    def load_weights(self, path: str):
        """Загрузка весов модели"""
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Укажите model_name или передайте объект model.")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Файл модели не найден: {path}")

        # state_dict = torch.load(path, map_location=self.device)
        state_dict = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        print(f'Веса загружены из {path}')

    def export_to_onnx(
            self,
            onnx_path: str = './lazy_data/models/model.onnx',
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
            save_model_path: str = './lazy_data/models/best_model.pth',
            save_logs_path: str = './lazy_data/logs/training_logs.json',
            save_checkpoint_path: str = None,
            load_checkpoint_path: str = None
    ):
        if self.trainer is None:
            raise RuntimeError(
                "Невозможно запустить fit(): не инициализирован Trainer. "
                "Проверьте наличие model, train_img_dirs, train_mask_dirs и loss_name.")

        os.makedirs(os.path.dirname(save_model_path) or '.', exist_ok=True)
        os.makedirs(os.path.dirname(save_logs_path) or '.', exist_ok=True)

        self.train_logs = self.trainer.fit(
            epochs=self.epochs,
            save_path=save_model_path,
            log_path=save_logs_path,
            save_checkpoint_path=save_checkpoint_path,
            resume_from=load_checkpoint_path
        )

        self.model_path = save_model_path

    def fit_with_optuna(
            self,
            trial,
            save_dir: str = './optuna_trials',
            epochs: int = None,
            use_checkpoints: bool | None = None
    ):
        """
        Метод для обучения с поддержкой Optuna pruning.
        Возвращает лучший val_loss для минимизации.
        """
        if self.trainer is None:
            raise RuntimeError(
                "Невозможно запустить fit_with_optuna(): не инициализирован Trainer."
            )

        # Создаем директорию для trial
        trial_dir = os.path.join(save_dir, f'trial_{trial.number}')
        os.makedirs(trial_dir, exist_ok=True)

        save_model_path = os.path.join(trial_dir, 'best_model.pth')
        save_logs_path = os.path.join(trial_dir, 'logs.json')
        save_checkpoint_path = os.path.join(trial_dir, 'checkpoint.pth') if use_checkpoints else None

        # Обучаем с передачей trial для pruning
        self.train_logs = self.trainer.fit(
            epochs=epochs or self.epochs,
            save_path=save_model_path,
            log_path=save_logs_path,
            save_checkpoint_path=save_checkpoint_path,
            optuna_trial=trial
        )

        # --- ИЗВЛЕЧЕНИЕ ЛУЧШЕГО VAL LOSS ---
        best_val_loss = float('inf')

        if self.train_logs and hasattr(self.train_logs, 'val_losses'):
            # self.train_logs.val_losses - это список чисел (float)
            if self.train_logs.val_losses:
                best_val_loss = min(self.train_logs.val_losses)

        return best_val_loss

    def draw_logs(
            self,
            logs_path: str = None,
            show_metrics: bool = True,
            metric_names: list[str] = None
    ):
        if metric_names is None:
            metric_names = self.metric_names

        if self.train_logs is not None or logs_path:
            plot_epochs_data(
                self.train_logs,
                logs_path=logs_path,
                show_metrics=show_metrics,
                metric_names=metric_names
            )
        else:
            raise FileNotFoundError(f"Файл модели не найден: {logs_path}")

    def _predict_mask(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            return_probabilities: bool = False,
            class_idx: int = 0,
            use_tiling: bool = None
    ):
        """
        Внутренний метод для получения маски и вероятностей из numpy array.

        Args:
            image_rgb: Изображение в формате RGB (H, W, C)
            threshold: Порог для бинаризации
            return_probabilities: Вернуть ли карту вероятностей
            class_idx: Индекс класса для многоклассовой модели

        Returns:
            tuple: (binary_mask, prob_map_resized, original_size)
        """
        if self.model is None:
            raise RuntimeError("Модель не инициализирована. Невозможно выполнить предсказание.")

        self.model.eval()

        use_tiling = (self.tile_size is not None) if use_tiling is None else use_tiling
        if use_tiling and self.tile_size:
            # Тайлинг: инференс в нативном разрешении, без ресайза/растяжения страницы
            original_size = (image_rgb.shape[1], image_rgb.shape[0])  # (Width, Height)
            prob_map = tiled_predict_probs(
                self.model,
                image_rgb,
                tile_size=self.tile_size,
                stride=self.tile_stride,
                device=self.device,
                mean=self._tiled_mean,
                std=self._tiled_std,
                pad_value=self.tile_pad_value,
                stitch_mode=self.tile_stitch_mode,
            )
            binary_mask = (prob_map >= threshold).astype(np.uint8)
            if return_probabilities:
                return binary_mask, prob_map, original_size
            return binary_mask, None, original_size

        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, '_conv_stem'):
            in_channels = self.model.encoder._conv_stem.in_channels
            if in_channels == 1 and image_rgb.ndim == 3 and image_rgb.shape[-1] == 3:
                image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                if image_rgb.ndim == 2:
                    image_rgb = np.expand_dims(image_rgb, axis=-1) 

        # Препроцессинг изображения
        input_tensor, original_size = preprocess_image_array_for_model(
            image_rgb,
            self.val_augmentation,
            self.device
        )

        with torch.no_grad():
            output = self.model(input_tensor)

        # Получаем карту вероятностей до постпроцессинга
        num_channels = output.shape[1]
        if num_channels == 1:
            prob_map_raw = torch.sigmoid(output).squeeze().cpu().numpy()
        else:
            probs = torch.softmax(output, dim=1)
            prob_map_raw = probs[:, class_idx, :, :].squeeze().cpu().numpy()

        # Ресайзим карту вероятностей до оригинального размера
        prob_map_resized = cv2.resize(prob_map_raw, original_size, interpolation=cv2.INTER_LINEAR)

        # Получаем бинарную маску через существующую функцию
        binary_mask = postprocess_prediction(
            output,
            threshold,
            original_size=original_size,
            return_probabilities=False  # Мы сами работаем с prob_map_resized
        )

        if return_probabilities:
            return binary_mask, prob_map_resized, original_size
        return binary_mask, None, original_size

    def predict_single(
            self,
            image_path: str,
            threshold: float = 0.5,
            visualize: bool = True,
            save_concat_path: str = None,
            save_mask_path: str = None,
            save_overlay_path: str = None,
            overlay_color: tuple[int] = (0, 255, 0),
            overlay_strength: float = 0.5,
            use_tiling: bool = None,
            return_probabilities: bool = False
    ):
        """
        Предсказание для одного изображения.

        Args:
            image_path: Путь к изображению
            threshold: Порог для бинаризации
            visualize: Показывать ли окно с визуализацией
            save_concat_path: Путь для сохранения конкатенации (оригинал + маска)
            save_mask_path: Путь для сохранения бинарной маски
            save_overlay_path: Путь для сохранения оверлея (маска, наложенная на изображение)
            overlay_color: Цвет оверлея в RGB, например (0, 255, 0)
            overlay_strength: Прозрачность оверлея (0-1)
            return_probabilities: Вернуть ли карту вероятностей

        Returns:
            binary_mask или (binary_mask, prob_map)
        """
        # Загружаем изображение
        image_cv = cv2.imread(image_path)
        if image_cv is None:
            raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

        binary_mask, prob_map, _ = self._predict_mask(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=True,
            use_tiling=use_tiling
        )

        if save_mask_path:
            os.makedirs(os.path.dirname(save_mask_path) or '.', exist_ok=True)
            cv2.imwrite(save_mask_path, binary_mask * 255)
            print(f'Mask saved to {save_mask_path}')

        if save_overlay_path:
            try:
                overlay_img = create_overlay_cv2(
                    image_rgb,
                    binary_mask,
                    color=overlay_color,
                    alpha=overlay_strength
                )
                h, w = image_rgb.shape[:2]
                if overlay_img.shape[:2] != (h, w):
                    overlay_img = cv2.resize(overlay_img, (w, h))
                os.makedirs(os.path.dirname(save_overlay_path) or '.', exist_ok=True)
                cv2.imwrite(save_overlay_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
                print(f'Overlay saved to {save_overlay_path}')
            except Exception as ex:
                print(f"Ошибка сохранения оверлея: {ex}")

        if visualize or save_concat_path:
            show_segmentation(
                image_rgb=image_rgb,
                binary_mask=binary_mask,
                save_path=save_concat_path,
                is_show=visualize
            )

        if return_probabilities:
            return binary_mask, prob_map
        return binary_mask

    def predict_image(
            self,
            image_rgb: np.ndarray,
            threshold: float = 0.5,
            use_tiling: bool = None,
            return_probabilities: bool = False
    ):
        """
        Предсказание для numpy array изображения.

        Args:
            image_rgb: Изображение в формате RGB (H, W, C)
            threshold: Порог для бинаризации
            return_probabilities: Вернуть ли карту вероятностей

        Returns:
            binary_mask или (binary_mask, prob_map)
        """
        binary_mask, prob_map, _ = self._predict_mask(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=True,
            use_tiling=use_tiling
        )

        if return_probabilities:
            return binary_mask, prob_map
        return binary_mask

    def predict_folder(
            self,
            input_dir: str,
            output_dir: str = './lazy_data/predictions/',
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
        if self.model is None:
            raise RuntimeError("Модель не инициализирована.")

        self.model.eval()

        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
        all_files = [
            os.path.join(input_dir, f)
            for f in os.listdir(input_dir)
            if f.lower().endswith(valid_extensions)
        ]
        all_files.sort()

        if not all_files:
            print(f"В папке {input_dir} не найдено изображений.")
            return

        masks_dir = os.path.join(output_dir, 'masks') if save_masks else None
        concat_dir = os.path.join(output_dir, 'concat') if save_concat else None
        overlays_dir = os.path.join(output_dir, 'overlays') if save_overlay else None
        if masks_dir: os.makedirs(masks_dir, exist_ok=True)
        if concat_dir: os.makedirs(concat_dir, exist_ok=True)
        if overlays_dir: os.makedirs(overlays_dir, exist_ok=True)

        inf_dataset = InferenceDataset(all_files)
        inf_loader = DataLoader(
            inf_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False,
            collate_fn=identity_collate
        )

        print(f"Обработка {len(all_files)} изображений (batch={batch_size}, save_workers={save_workers})...")

        executor = ThreadPoolExecutor(max_workers=save_workers)
        futures = []

        use_tiling = (self.tile_size is not None) if use_tiling is None else use_tiling

        def _save_task(pmap, ow, oh, n, e, img_rgb):
            # Ресайз маски
            resized = cv2.resize(pmap, (ow, oh), interpolation=cv2.INTER_LINEAR)
            binary = (resized >= threshold).astype(np.uint8)

            # 1. Сохранение отдельной маски (как было)
            if save_masks and masks_dir:
                cv2.imwrite(os.path.join(masks_dir, f"{n}{mask_suffix}.png"), binary * 255)

            # 2. Оверлей (маска, наложенная на изображение) — нужен
            #    и для отдельной папки overlays, и для конката
            overlay_img = None
            if (save_overlay and overlays_dir) or (save_concat and concat_dir):
                try:
                    overlay_img = create_overlay_cv2(
                        img_rgb,
                        binary,
                        color=overlay_color,
                        alpha=overlay_strength
                    )
                    h, w = img_rgb.shape[:2]
                    if overlay_img.shape[:2] != (h, w):
                        overlay_img = cv2.resize(overlay_img, (w, h))
                except Exception as ex:
                    print(f"Ошибка создания оверлея {n}: {ex}")

            # 3. Сохранение оверлея отдельным файлом
            if save_overlay and overlays_dir and overlay_img is not None:
                try:
                    save_path = os.path.join(overlays_dir, f"{n}{overlay_suffix}{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
                except Exception as ex:
                    print(f"Ошибка сохранения оверлея {n}: {ex}")

            # 4. Сохранение тройного конката (Оригинал + Маска + Оверлей)
            if save_concat and concat_dir and overlay_img is not None:
                try:
                    # Создаем визуализацию маски (3 канала, чтобы можно было склеить с RGB)
                    # binary имеет форму (H, W), превращаем в (H, W, 3)
                    mask_viz = np.stack([binary * 255] * 3, axis=-1)

                    # Убеждаемся, что все части одного размера
                    h, w = img_rgb.shape[:2]
                    if mask_viz.shape[:2] != (h, w):
                        mask_viz = cv2.resize(mask_viz, (w, h))

                    # Горизонтальная склейка: [Оригинал | Маска | Оверлей]
                    concat_result = np.hstack([img_rgb, mask_viz, overlay_img])

                    # Сохраняем (конвертируем RGB -> BGR для OpenCV)
                    save_path = os.path.join(concat_dir, f"{n}{viz_suffix}{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(concat_result, cv2.COLOR_RGB2BGR))

                except Exception as ex:
                    print(f"Ошибка сохранения конката {n}: {ex}")

        with torch.no_grad():
            for batch in tqdm(inf_loader, desc="Processing"):
                if use_tiling:
                    # Тайловая ветка: карта вероятностей в нативном разрешении
                    for item in batch:
                        if not item['valid']:
                            continue
                        prob_map_np = tiled_predict_probs(
                            self.model,
                            item['image_rgb'],
                            tile_size=self.tile_size,
                            stride=self.tile_stride,
                            device=self.device,
                            mean=self._tiled_mean,
                            std=self._tiled_std,
                            pad_value=self.tile_pad_value,
                            stitch_mode=self.tile_stitch_mode,
                        )
                        orig_w, orig_h = item['original_size']
                        name, ext = os.path.splitext(item['filename'])
                        future = executor.submit(_save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb'])
                        futures.append(future)
                    continue

                processed_tensors = []
                batch_metadata = []

                for item in batch:
                    if not item['valid']: continue
                    augmented = self.val_augmentation(image=item['image_rgb'])
                    processed_tensors.append(augmented['image'])
                    batch_metadata.append(item)

                if not processed_tensors: continue

                input_batch = torch.stack(processed_tensors).to(self.device, non_blocking=True)
                outputs = self.model(input_batch)

                if outputs.shape[1] == 1:
                    probs = torch.sigmoid(outputs).squeeze(1)
                else:
                    probs = torch.softmax(outputs, dim=1)[:, 0, :, :]

                probs_cpu = probs.cpu().numpy()

                for i in range(len(batch_metadata)):
                    item = batch_metadata[i]
                    prob_map_np = probs_cpu[i]
                    orig_w, orig_h = item['original_size']
                    name, ext = os.path.splitext(item['filename'])

                    future = executor.submit(_save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb'])
                    futures.append(future)

                del input_batch, outputs, probs, probs_cpu, processed_tensors
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Ожидаем завершения записи
        for f in tqdm(futures, desc="Saving"):
            f.result()

        executor.shutdown(wait=True)
        gc.collect()
        print(f"Готово! Результаты в {output_dir}")

    def visualize_heatmap_contours(
            self,
            image_path: str,
            min_threshold: float = 1e-5,
            save_path: str = None,
            is_show: bool = True,
            class_idx: int = 0
    ):
        """
        Визуализирует все контуры патологии и подписывает диапазон их активации.
        Текст автоматически корректируется, чтобы не выходить за границы изображения.
        """
        if self.model is None:
            raise RuntimeError("Модель не инициализирована.")

        # Загружаем изображение
        image_cv = cv2.imread(image_path)
        if image_cv is None:
            raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

        # Используем новый метод для получения данных
        _, prob_map, original_size = self._predict_mask(
            image_rgb=image_rgb,
            threshold=0.5,  # Порог здесь не важен, т.к. мы используем prob_map
            return_probabilities=True,
            class_idx=class_idx
        )

        h, w = original_size
        vis_img = image_rgb.copy()

        # Находим все связные компоненты выше min_threshold
        binary_mask = (prob_map >= min_threshold).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

        print(f"Найдено {num_labels - 1} компонент(ов) выше порога {min_threshold}")

        # Цвета для различения компонентов
        colors = [
            (0, 255, 0),
            (255, 0, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.35  # Уменьшенный шрифт
        thickness = 1

        for label in range(1, num_labels):  # Пропускаем фон (label=0)
            component_mask = (labels == label).astype(np.uint8)

            # Вычисляем min и max вероятности ВНУТРИ этого компонента
            component_probs = prob_map[component_mask > 0]

            if component_probs.size == 0:
                continue

            p_min = component_probs.min()
            p_max = component_probs.max()

            # Находим контур компонента
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            color = colors[(label - 1) % len(colors)]

            # Рисуем контур
            cv2.drawContours(vis_img, contours, -1, color, 2)

            # Формируем подпись
            text = f"{p_min:.5f}-{p_max:.3f}"

            # Определяем начальную позицию рядом с центроидом
            cx, cy = centroids[label]
            start_x = int(cx) + 5
            start_y = int(cy) - 5

            # --- ЛОГИКА ОГРАНИЧЕНИЯ ТЕКСТА В РАМКАХ ИЗОБРАЖЕНИЯ ---
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

            # Корректировка по X (чтобы не уходило за правый край)
            if start_x + text_w > w:
                start_x = w - text_w - 2

            # Корректировка по Y (чтобы не уходило за нижний край)
            # text_h измеряется от базовой линии вверх, но нам нужно учесть и baseline
            if start_y + baseline > h:
                start_y = h - baseline - 2

            # Дополнительная проверка, чтобы текст не уходил за левый/верхний край при сильном сдвиге
            start_x = max(2, start_x)
            start_y = max(text_h + 2, start_y)

            text_pos = (start_x, start_y)

            # Рисуем тень (черная подложка) для читаемости
            cv2.putText(vis_img, text, text_pos, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            # Рисуем основной текст
            cv2.putText(vis_img, text, text_pos, font, font_scale, color, thickness, cv2.LINE_AA)

        if save_path:
            if not os.path.splitext(save_path)[1]:
                save_path += '.png'
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            cv2.imwrite(save_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
            print(f"Визуализация сохранена в {save_path}")

        if is_show:
            try:
                cv2.imshow('Heatmap Contours Visualization', cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except Exception:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(12, 12))
                plt.imshow(vis_img)
                plt.title(f'Contours & Activation Ranges (thr >= {min_threshold})')
                plt.axis('off')
                plt.show()

        return vis_img

    def visualize_folder_heatmaps(
            self,
            input_dir: str,
            output_dir: str = './lazy_data/heatmap_viz/',
            min_threshold: float = 1e-5,
            class_idx: int = 0,
            save_contours_only: bool = False
    ):
        """
        Пакетная визуализация тепловых карт и контуров для всех изображений в папке.

        Args:
            input_dir: Папка с исходными изображениями.
            output_dir: Папка для сохранения результатов.
            min_threshold: Минимальный порог чувствительности.
            class_idx: Индекс класса патологии.
            save_contours_only: Если True, сохраняет только изображение с разметкой (без оригинала рядом).
        """
        if self.model is None:
            raise RuntimeError("Модель не инициализирована.")

        self.model.eval()
        os.makedirs(output_dir, exist_ok=True)

        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
        files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]

        if not files:
            print(f"В папке {input_dir} не найдено изображений.")
            return

        print(f"Начинаю пакетную обработку {len(files)} изображений...")

        for filename in tqdm(files, desc="Processing Heatmaps"):
            img_path = os.path.join(input_dir, filename)
            name, ext = os.path.splitext(filename)

            try:
                # Загружаем изображение
                image_cv = cv2.imread(img_path)
                if image_cv is None:
                    raise FileNotFoundError(f"Не удалось прочитать изображение: {img_path}")
                image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

                # Теперь используем единый метод для получения данных
                _, prob_map, original_size = self._predict_mask(
                    image_rgb=image_rgb,
                    threshold=0.5,
                    return_probabilities=True,
                    class_idx=class_idx
                )

                h, w = original_size
                vis_img = image_rgb.copy()

                binary_mask = (prob_map >= min_threshold).astype(np.uint8)
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

                colors = [
                    (0, 255, 0), (255, 0, 0),
                    (0, 255, 255), (255, 0, 255), (255, 255, 0)
                ]

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.35
                thickness = 1

                for label in range(1, num_labels):
                    component_mask = (labels == label).astype(np.uint8)
                    component_probs = prob_map[component_mask > 0]

                    if component_probs.size == 0: continue

                    p_min = component_probs.min()
                    p_max = component_probs.max()

                    contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    color = colors[(label - 1) % len(colors)]

                    cv2.drawContours(vis_img, contours, -1, color, 2)

                    text = f"{p_min:.5f}-{p_max:.3f}"
                    cx, cy = centroids[label]
                    start_x = int(cx) + 5
                    start_y = int(cy) - 5

                    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

                    if start_x + text_w > w: start_x = w - text_w - 2
                    if start_y + baseline > h: start_y = h - baseline - 2
                    start_x = max(2, start_x)
                    start_y = max(text_h + 2, start_y)

                    text_pos = (start_x, start_y)
                    cv2.putText(vis_img, text, text_pos, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
                    cv2.putText(vis_img, text, text_pos, font, font_scale, color, thickness, cv2.LINE_AA)

                # Сохранение результата
                save_name = f"{name}_viz{ext}"
                save_path = os.path.join(output_dir, save_name)
                cv2.imwrite(save_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))

            except Exception as e:
                print(f"Ошибка при обработке {filename}: {e}")

        print(f"Готово! Результаты сохранены в {output_dir}")