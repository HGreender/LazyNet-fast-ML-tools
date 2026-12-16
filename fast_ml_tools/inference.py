"""Единый пайплайн инференса сегментации.

Вся логика «препроцессинг → forward → постпроцессинг → сохранение/визуализация»
собрана здесь; SegmentationNet делегирует инференс этому классу. Дублирование между
predict_single / predict_folder / visualize_* устранено.
"""
from __future__ import annotations

import gc
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm

from fast_ml_tools.ml.datasets import InferenceDataset
from fast_ml_tools.ml.utils import (
    get_model_in_channels,
    postprocess_prediction,
    preprocess_image_array_for_model,
    tiled_predict_probs,
)
from fast_ml_tools.paths import PathArg
from fast_ml_tools.visualization import create_overlay_cv2, show_segmentation

VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')



def identity_collate(my_batch):
    return my_batch


def _read_image_rgb(image_path: PathArg) -> np.ndarray:
    image_cv = cv2.imread(os.fspath(image_path))
    if image_cv is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {image_path}")
    return cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)


def _list_images(input_dir: PathArg) -> list[str]:
    files = [
        os.path.join(os.fspath(input_dir), f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(VALID_EXTENSIONS)
    ]
    files.sort()
    return files


class SegmentationPredictor:
    """Инференс бинарной/многоклассовой сегментации: массивы, файлы, папки.

    Args:
        model: обученная nn.Module (логиты на выходе).
        device: устройство для инференса.
        val_augmentation: albumentations-пайплайн нормализации (как при валидации).
        tile_size/tile_stride: параметры тайлового инференса в нативном масштабе.
        tile_pad_value: чем дополняются края тайлов (0 — чёрный, 255 — белый).
        tile_stitch_mode: 'mean' или 'max' — объединение вероятностей в перекрытиях.
        tiled_mean/tiled_std: нормализация для тайлового инференса.
    """

    def __init__(self,
                 model,
                 device,
                 val_augmentation,
                 tile_size: int | None = None,
                 tile_stride: int | float | None = None,
                 tile_pad_value: int = 0,
                 tile_stitch_mode: str = "mean",
                 tiled_mean: list[float] | None = None,
                 tiled_std: list[float] | None = None):
        if model is None:
            raise RuntimeError("Модель не инициализирована. Невозможно выполнить предсказание.")
        self.model = model
        self.device = device
        self.val_augmentation = val_augmentation
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_pad_value = tile_pad_value
        self.tile_stitch_mode = tile_stitch_mode
        self.tiled_mean = tiled_mean
        self.tiled_std = tiled_std

    # ------------------------------------------------------------------ ядро

    def predict_array(self,
                      image_rgb: np.ndarray,
                      threshold: float = 0.5,
                      return_probabilities: bool = False,
                      class_idx: int = 0,
                      use_tiling: bool | None = None):
        """Маска (и опционально карта вероятностей) для numpy-изображения RGB.

        Returns:
            tuple: (binary_mask, prob_map | None, original_size)
        """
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
                mean=self.tiled_mean,
                std=self.tiled_std,
                pad_value=self.tile_pad_value,
                stitch_mode=self.tile_stitch_mode,
            )
            binary_mask = (prob_map >= threshold).astype(np.uint8)
            if return_probabilities:
                return binary_mask, prob_map, original_size
            return binary_mask, None, original_size

        in_channels = get_model_in_channels(self.model)
        if in_channels == 1 and image_rgb.ndim == 3 and image_rgb.shape[-1] == 3:
                image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
                if image_rgb.ndim == 2:
                    image_rgb = np.expand_dims(image_rgb, axis=-1)

        input_tensor, original_size = preprocess_image_array_for_model(
            image_rgb, self.val_augmentation, self.device)

        with torch.no_grad():
            output = self.model(input_tensor)

        num_channels = output.shape[1]
        if num_channels == 1:
            prob_map_raw = torch.sigmoid(output).squeeze().cpu().numpy()
        else:
            probs = torch.softmax(output, dim=1)
            prob_map_raw = probs[:, class_idx, :, :].squeeze().cpu().numpy()

        prob_map_resized = cv2.resize(prob_map_raw, original_size, interpolation=cv2.INTER_LINEAR)
        # return_probabilities=False → постпроцесс гарантированно возвращает mask
        binary_mask = cast(np.ndarray, postprocess_prediction(
            output, threshold, original_size=original_size,
            return_probabilities=False))

        if return_probabilities:
            return binary_mask, prob_map_resized, original_size
        return binary_mask, None, original_size
    def predict_path(self,
                     image_path: PathArg,
                     threshold: float = 0.5,
                     visualize: bool = True,
                     save_concat_path: PathArg | None = None,
                     save_mask_path: PathArg | None = None,
                     save_overlay_path: PathArg | None = None,
                     overlay_color: tuple[int, ...] = (0, 255, 0),
                     overlay_strength: float = 0.5,
                     use_tiling: bool | None = None,
                     return_probabilities: bool = False):
        """Предсказание для одного файла с опциональным сохранением артефактов."""
        image_rgb = _read_image_rgb(image_path)
        binary_mask, prob_map, _ = self.predict_array(
            image_rgb=image_rgb,
            threshold=threshold,
            return_probabilities=True,
            use_tiling=use_tiling,
        )

        if save_mask_path:
            os.makedirs(os.path.dirname(save_mask_path) or '.', exist_ok=True)
            cv2.imwrite(save_mask_path, binary_mask * 255)
            logger.info(f'Mask saved to {save_mask_path}')

        if save_overlay_path:
            try:
                overlay_img = create_overlay_cv2(image_rgb, binary_mask,
                                                 color=overlay_color, alpha=overlay_strength)
                h, w = image_rgb.shape[:2]
                if overlay_img.shape[:2] != (h, w):
                    overlay_img = cv2.resize(overlay_img, (w, h))
                os.makedirs(os.path.dirname(save_overlay_path) or '.', exist_ok=True)
                cv2.imwrite(save_overlay_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
                logger.info(f'Overlay saved to {save_overlay_path}')
            except Exception as ex:
                logger.warning(f"Ошибка сохранения оверлея: {ex}")

        if visualize or save_concat_path:
            show_segmentation(image_rgb=image_rgb, binary_mask=binary_mask,
                              save_path=save_concat_path, is_show=visualize)

        if return_probabilities:
            return binary_mask, prob_map
        return binary_mask

    # -------------------------------------------------------------- папки

    def predict_folder(self,
                       input_dir: PathArg,
                       output_dir: PathArg = './fml_data/predictions/',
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
                       overlay_color: tuple[int, ...] = (0, 255, 0),
                       overlay_strength: float = 0.5,
                       use_tiling: bool | None = None):
        """Пакетный инференс папки: маски, оверлеи и тройные конкаты."""
        self.model.eval()

        all_files = _list_images(input_dir)
        if not all_files:
            logger.warning(f"В папке {input_dir} не найдено изображений.")
            return

        masks_dir = os.path.join(output_dir, 'masks') if save_masks else None
        concat_dir = os.path.join(output_dir, 'concat') if save_concat else None
        overlays_dir = os.path.join(output_dir, 'overlays') if save_overlay else None
        if masks_dir:
            os.makedirs(masks_dir, exist_ok=True)
        if concat_dir:
            os.makedirs(concat_dir, exist_ok=True)
        if overlays_dir:
            os.makedirs(overlays_dir, exist_ok=True)

        inf_dataset = InferenceDataset(all_files)
        inf_loader = DataLoader(
            inf_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=False,
            collate_fn=identity_collate
        )

        logger.info(
            f"Обработка {len(all_files)} изображений (batch={batch_size}, save_workers={save_workers})..."
        )

        executor = ThreadPoolExecutor(max_workers=save_workers)
        futures = []

        use_tiling = (self.tile_size is not None) if use_tiling is None else use_tiling

        def _save_task(pmap, ow, oh, n, e, img_rgb):
            resized = cv2.resize(pmap, (ow, oh), interpolation=cv2.INTER_LINEAR)
            binary = (resized >= threshold).astype(np.uint8)

            if save_masks and masks_dir:
                cv2.imwrite(os.path.join(masks_dir, f"{n}{mask_suffix}.png"), binary * 255)

            overlay_img = None
            if (save_overlay and overlays_dir) or (save_concat and concat_dir):
                try:
                    overlay_img = create_overlay_cv2(img_rgb, binary,
                                                     color=overlay_color, alpha=overlay_strength)
                    h, w = img_rgb.shape[:2]
                    if overlay_img.shape[:2] != (h, w):
                        overlay_img = cv2.resize(overlay_img, (w, h))
                except Exception as ex:
                    logger.warning(f"Ошибка создания оверлея {n}: {ex}")

            if save_overlay and overlays_dir and overlay_img is not None:
                try:
                    save_path = os.path.join(overlays_dir, f"{n}{overlay_suffix}{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))
                except Exception as ex:
                    logger.warning(f"Ошибка сохранения оверлея {n}: {ex}")

            if save_concat and concat_dir and overlay_img is not None:
                try:
                    mask_viz = np.stack([binary * 255] * 3, axis=-1)
                    h, w = img_rgb.shape[:2]
                    if mask_viz.shape[:2] != (h, w):
                        mask_viz = cv2.resize(mask_viz, (w, h))
                    concat_result = np.hstack([img_rgb, mask_viz, overlay_img])
                    save_path = os.path.join(concat_dir, f"{n}{viz_suffix}{e}")
                    cv2.imwrite(save_path, cv2.cvtColor(concat_result, cv2.COLOR_RGB2BGR))
                except Exception as ex:
                    logger.warning(f"Ошибка сохранения конката {n}: {ex}")

        with torch.no_grad():
            for batch in tqdm(inf_loader, desc="Processing"):
                if use_tiling:
                    if self.tile_size is None:
                        raise ValueError(
                            "Включён тайловый инференс (use_tiling=True), "
                            "но tile_size не задан")
                    for item in batch:
                        if not item['valid']:
                            continue
                        prob_map_np = tiled_predict_probs(
                            self.model,
                            item['image_rgb'],
                            tile_size=self.tile_size,
                            stride=self.tile_stride,
                            device=self.device,
                            mean=self.tiled_mean,
                            std=self.tiled_std,
                            pad_value=self.tile_pad_value,
                            stitch_mode=self.tile_stitch_mode,
                        )
                        orig_w, orig_h = item['original_size']
                        name, ext = os.path.splitext(item['filename'])
                        futures.append(executor.submit(
                            _save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb']))
                    continue

                processed_tensors = []
                batch_metadata = []

                for item in batch:
                    if not item['valid']:
                        continue
                    augmented = self.val_augmentation(image=item['image_rgb'])
                    processed_tensors.append(augmented['image'])
                    batch_metadata.append(item)

                if not processed_tensors:
                    continue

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
                    futures.append(executor.submit(
                        _save_task, prob_map_np, orig_w, orig_h, name, ext, item['image_rgb']))

                del input_batch, outputs, probs, probs_cpu, processed_tensors
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        for f in tqdm(futures, desc="Saving"):
            f.result()

        executor.shutdown(wait=True)
        gc.collect()
        logger.info(f"Готово! Результаты в {output_dir}")

    # --------------------------------------------------------- контуры/heatmap

    @staticmethod
    def draw_contours(prob_map: np.ndarray,
                      image_rgb: np.ndarray,
                      min_threshold: float = 1e-5) -> np.ndarray:
        """Рисует контуры связных компонент выше min_threshold с подписью диапазона активации.

        Единая реализация для одиночной и пакетной визуализации (устраняет
        дублирование visualize_heatmap_contours / visualize_folder_heatmaps).
        """
        h, w = image_rgb.shape[:2]
        vis_img: np.ndarray = image_rgb.copy()

        binary_mask = (prob_map >= min_threshold).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

        colors = [
            (0, 255, 0), (255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0),
        ]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.35
        thickness = 1

        for label in range(1, num_labels):
            component_mask = (labels == label).astype(np.uint8)
            component_probs = prob_map[component_mask > 0]
            if component_probs.size == 0:
                continue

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
            if start_x + text_w > w:
                start_x = w - text_w - 2
            if start_y + baseline > h:
                start_y = h - baseline - 2
            start_x = max(2, start_x)
            start_y = max(text_h + 2, start_y)

            text_pos = (start_x, start_y)
            cv2.putText(vis_img, text, text_pos, font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(vis_img, text, text_pos, font, font_scale, color, thickness, cv2.LINE_AA)

        return vis_img

    def visualize_path(self,
                       image_path: PathArg,
                       min_threshold: float = 1e-5,
                       save_path: PathArg | None = None,
                       is_show: bool = True,
                       class_idx: int = 0,
                       use_tiling: bool | None = None) -> np.ndarray:
        """Визуализация контуров и диапазонов активации для одного изображения."""
        image_rgb = _read_image_rgb(image_path)
        _, prob_map, _ = self.predict_array(
            image_rgb=image_rgb, threshold=0.5,
            return_probabilities=True, class_idx=class_idx, use_tiling=use_tiling)

        vis_img = self.draw_contours(prob_map, image_rgb, min_threshold=min_threshold)

        if save_path:
            # Path-safe добавление расширения (str-конкатенация не работает с Path)
            save_path = Path(os.fspath(save_path))
            if not save_path.suffix:
                save_path = save_path.with_suffix('.png')
            os.makedirs(save_path.parent, exist_ok=True)
            cv2.imwrite(os.fspath(save_path), cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
            logger.info(f"Визуализация сохранена в {save_path}")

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

    def visualize_folder(self,
                         input_dir: PathArg,
                         output_dir: PathArg = './fml_data/heatmap_viz/',
                         min_threshold: float = 1e-5,
                         class_idx: int = 0,
                         use_tiling: bool | None = None):
        """Пакетная визуализация контуров для всех изображений в папке."""
        self.model.eval()
        os.makedirs(output_dir, exist_ok=True)

        files = _list_images(input_dir)
        if not files:
            logger.warning(f"В папке {input_dir} не найдено изображений.")
            return

        logger.info(f"Начинаю пакетную обработку {len(files)} изображений...")

        for img_path in tqdm(files, desc="Processing Heatmaps"):
            filename = os.path.basename(img_path)
            name, ext = os.path.splitext(filename)
            try:
                image_rgb = _read_image_rgb(img_path)
                _, prob_map, _ = self.predict_array(
                    image_rgb=image_rgb, threshold=0.5,
                    return_probabilities=True, class_idx=class_idx, use_tiling=use_tiling)
                vis_img = self.draw_contours(prob_map, image_rgb, min_threshold=min_threshold)
                cv2.imwrite(os.path.join(output_dir, f"{name}_viz{ext}"),
                            cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
            except Exception as e:
                logger.warning(f"Ошибка при обработке {filename}: {e}")

        logger.info(f"Готово! Результаты сохранены в {output_dir}")
