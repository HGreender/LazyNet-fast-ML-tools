import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from fast_ml_tools.ml.utils.tiling import (
    compute_tile_starts,
    crop_tile_padded,
    resolve_stride,
)


def _image_size(path: str) -> tuple[int, int]:
    """Возвращает размер изображения (H, W), читая его с диска."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.shape[:2]


def _build_tile_samples(samples, tile_size, tile_stride):
    """
    Раскрывает пары (img_path, mask_path) в список (img_path, mask_path, y0, x0)
    с перекрывающимися тайлами, режущимися в нативном масштабе.

    Returns:
        (tile_samples, tile_counts): tile_counts - число тайлов на каждую пару.
    """
    if not tile_size:
        return [(img_path, mask_path, 0, 0) for img_path, mask_path in samples], [1] * len(samples)

    tile_stride = resolve_stride(tile_size, tile_stride)
    tile_samples = []
    tile_counts = []
    for img_path, mask_path in samples:
        h, w = _image_size(img_path)
        starts = compute_tile_starts((h, w), tile_size, tile_stride)
        tile_samples.extend((img_path, mask_path, y0, x0) for (y0, x0) in starts)
        tile_counts.append(len(starts))
    return tile_samples, tile_counts


def _mask_boxes(mask_bin: np.ndarray, min_pixels_threshold: int) -> list[tuple[int, int]]:
    """Центры (cy, cx) связных компонент бинарной маски с площадью >= min_pixels_threshold."""
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask_bin.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, num):
        left, top, bw, bh, area = stats[i]
        if area >= min_pixels_threshold:
            boxes.append((top + bh // 2, left + bw // 2))
    return boxes


def _build_random_crops(samples, tile_size, crops_per_page, seed, epoch,
                        min_pixels_threshold, positive_crop_prob):
    """
    Генерирует случайные кропы target size в нативном масштабе на одну эпоху.

    С вероятностью positive_crop_prob центр кропа берётся из GT-бабла (с джиттером
    +-tile_size/4), чтобы кроп гарантированно содержал бабл; иначе центр равномерный
    по странице. Кропы могут выходить за края страницы (в __getitem__ дополняются нулями).

    Returns:
        (crops, crop_positive): crops - список (img_path, mask_path, y0, x0);
        crop_positive - список bool: содержит ли кроп хотя бы min_pixels_threshold
        positive-пикселей.
    """
    rng = np.random.default_rng(seed + epoch)
    crops = []
    crop_positive = []
    for img_path, mask_path in samples:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")
        h, w = mask.shape[:2]
        mask_bin = mask > 127
        boxes = _mask_boxes(mask_bin, min_pixels_threshold)
        for _ in range(crops_per_page):
            if boxes and rng.random() < positive_crop_prob:
                cy, cx = boxes[int(rng.integers(len(boxes)))]
                jitter = tile_size // 4
                jitter_y = int(rng.integers(-jitter, jitter + 1))
                jitter_x = int(rng.integers(-jitter, jitter + 1))
                y0 = int(np.clip(cy - tile_size // 2 + jitter_y, 0, max(0, h - 1)))
                x0 = int(np.clip(cx - tile_size // 2 + jitter_x, 0, max(0, w - 1)))
            else:
                y0 = int(rng.integers(0, max(1, h)))
                x0 = int(rng.integers(0, max(1, w)))
            y1, x1 = min(y0 + tile_size, h), min(x0 + tile_size, w)
            crops.append((img_path, mask_path, y0, x0))
            crop_positive.append(int(mask_bin[y0:y1, x0:x1].sum()) >= min_pixels_threshold)
    return crops, crop_positive


class CropWeightedSampler(Sampler):
    """
    Сэмплер для random-crop датасетов: веса читаются из датасета в начале каждой
    эпохи (после set_epoch), поэтому остаются синхронными с перегенерированными кропами.
    """

    def __init__(self, dataset, positive_weight: float = 5.0):
        self.dataset = dataset
        self.positive_weight = positive_weight

    def __iter__(self):
        weights = torch.tensor([self.positive_weight if p else 1.0
                                for p in self.dataset.crop_positive], dtype=torch.float32)
        idx = torch.multinomial(weights, num_samples=len(self.dataset), replacement=True)
        return iter(idx.tolist())

    def __len__(self):
        return len(self.dataset)


def _prepare_sample(image, mask, augmentation):
    """Аугментация (если задана) и приведение к тензорам: image (C,H,W) float [0,1], mask (1,H,W)."""
    if augmentation:
        augmented = augmentation(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

    if isinstance(image, np.ndarray):
        # HWC -> CHW и нормализация к [0, 1]
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
    elif isinstance(image, torch.Tensor):
        # Если аугментация вернула tensor, убедимся что он float
        if image.dtype == torch.uint8:
            image = image.float() / 255.0

    if isinstance(mask, np.ndarray):
        mask = torch.from_numpy(mask)

    # Убедимся, что у маски есть размерность канала (1, H, W)
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    return image, mask


class InferenceDataset(Dataset):
    """
    Легкий датасет для пакетного инференса.
    Читает изображения с диска и возвращает их в формате RGB вместе с метаданными.
    Аугментация применяется отдельно перед подачей в модель.
    """
    def __init__(self, file_paths: list[str]):
        """
        Args:
            file_paths: Список полных путей к изображениям.
        """
        self.file_paths = file_paths

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> dict:
        path = self.file_paths[idx]

        # Чтение изображения
        img_cv = cv2.imread(path)

        if img_cv is None:
            # Возвращаем словарь с флагом ошибки, чтобы DataLoader не упал,
            # а мы могли пропустить этот файл в цикле обработки
            return {
                'valid': False,
                'path': path,
                'filename': os.path.basename(path),
                'image_rgb': None,
                'original_size': None
            }

        # Конвертация BGR -> RGB
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        return {
            'valid': True,
            'path': path,
            'filename': os.path.basename(path),
            'image_rgb': img_rgb,
            'original_size': (w, h)  # (Width, Height) для совместимости с cv2.resize
        }


class MultiDirsDataset(Dataset):
    """
    Датасет для работы с несколькими папками изображений и масок.
    Собирает все валидные пары изображение-маска из всех указанных папок.
    Поддерживает несколько суффиксов для масок.
    """

    def __init__(
            self,
            img_dirs: list[str],
            mask_dirs: list[str],
            augmentation=None,
            mask_suffix: str | list[str] = "",
            tile_size: int = None,
            tile_stride: int | float | None = None,
            tile_mode: str = "random",
            crops_per_page: int = 1,
            positive_crop_prob: float = 0.5,
            crop_seed: int = 0,
            min_pixels_threshold: int = 10
    ):
        """
        Args:
            img_dirs: Список путей к папкам с изображениями
            mask_dirs: Список путей к папкам с масками (должен быть той же длины, что и img_dirs)
            augmentation: Функция аугментации (опционально)
            mask_suffix: Постфикс для имени файла маски (str или list[str]).
                         Например, "_mask" или ["_mask", "_seg", ""]
            tile_size: Сторона тайла для обучения по тайлам (опционально).
            tile_stride: Шаг между тайлами: пиксели или доля в (0, 1] от
                         tile_size; по умолчанию tile_size * 3 // 4.
            tile_mode: 'random' - случайные кропы target size на эпоху (по умолчанию),
                       'grid' - сетка перекрывающихся тайлов.
            crops_per_page: Число кропов на страницу в режиме 'random'.
            positive_crop_prob: Вероятность того, что центр кропа берётся из GT-бабла.
            crop_seed: Seed генерации кропов.
            min_pixels_threshold: Минимум positive-пикселей для positive-кропа.
        """
        if len(img_dirs) != len(mask_dirs):
            raise ValueError(f"Количество папок с изображениями ({len(img_dirs)}) "
                             f"не совпадает с количеством папок с масками ({len(mask_dirs)})")

        self.augmentation = augmentation
        self.mask_suffixes = _normalize_mask_suffix(mask_suffix)
        self.samples = []  # Список кортежей (img_path, mask_path)

        # Собираем все валидные пары из всех папок
        for img_dir, mask_dir in zip(img_dirs, mask_dirs, strict=False):
            if not os.path.exists(img_dir):
                print(f"Предупреждение: Папка {img_dir} не существует, пропускаем")
                continue
            if not os.path.exists(mask_dir):
                print(f"Предупреждение: Папка {mask_dir} не существует, пропускаем")
                continue

            # Получаем список всех изображений в текущей папке
            valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
            all_imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(valid_extensions)]

            for img_name in all_imgs:
                name_without_ext = os.path.splitext(img_name)[0]
                # Ищем маску с любым из указанных суффиксов
                mask_path = _find_mask_file(mask_dir, name_without_ext, self.mask_suffixes)

                if mask_path:
                    img_path = os.path.join(img_dir, img_name)
                    self.samples.append((img_path, mask_path))

        print(f"MultiDirsDataset: найдено {len(self.samples)} валидных пар изображение-маска")

        if len(self.samples) == 0:
            raise ValueError("Не найдено ни одной валидной пары изображение-маска!")

        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_mode = tile_mode if tile_size else None
        if self.tile_mode not in (None, "random", "grid"):
            raise ValueError(f"tile_mode должен быть 'random' или 'grid', получен {tile_mode}")
        self.crops_per_page = crops_per_page
        self.positive_crop_prob = positive_crop_prob
        self.crop_seed = crop_seed
        self.min_pixels_threshold = min_pixels_threshold
        if self.tile_mode == "random":
            self.crops, self.crop_positive = _build_random_crops(
                self.samples, tile_size, crops_per_page, crop_seed, 0,
                min_pixels_threshold, positive_crop_prob)
            self.tile_counts = [crops_per_page] * len(self.samples)
            self.tile_samples = self.crops
        else:
            self.crops, self.crop_positive = None, None
            self.tile_samples, self.tile_counts = _build_tile_samples(self.samples, tile_size, tile_stride)

    def __len__(self):
        return len(self.tile_samples)

    def set_epoch(self, epoch: int):
        """Перегенерирует случайные кропы для указанной эпохи (только tile_mode='random')."""
        if self.tile_mode != "random":
            return
        self.crops, self.crop_positive = _build_random_crops(
            self.samples, self.tile_size, self.crops_per_page, self.crop_seed, epoch,
            self.min_pixels_threshold, self.positive_crop_prob)
        self.tile_samples = self.crops

    def __getitem__(self, idx):
        if self.tile_mode == "random":
            img_path, mask_path, y0, x0 = self.crops[idx]
        else:
            img_path, mask_path, y0, x0 = self.tile_samples[idx]

        # Чтение изображения
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Чтение маски
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Вырезка тайла в нативном масштабе (с дополнением, если окно выходит за край)
        if self.tile_size:
            image = crop_tile_padded(image, y0, x0, self.tile_size, 0)
            mask = crop_tile_padded(mask, y0, x0, self.tile_size, 0)

        # Нормализация маски к 0/1 (float32)
        mask = (mask > 127).astype(np.float32)

        return _prepare_sample(image, mask, self.augmentation)


class MultiDirsDatasetFromSamples(Dataset):
    """
    Датасет, созданный из готового списка пар (img_path, mask_path).
    Используется внутри create_train_val_datasets_from_multiple_dirs.
    """

    def __init__(self, samples: list[tuple[str, str]], augmentation=None,
                 tile_size: int = None, tile_stride: int | float | None = None,
                 tile_mode: str = "random",
                 crops_per_page: int = 1,
                 positive_crop_prob: float = 0.5,
                 crop_seed: int = 0,
                 min_pixels_threshold: int = 10):
        """
        Args:
            samples: Список кортежей (img_path, mask_path)
            augmentation: Функция аугментации (опционально)
            tile_size: Сторона тайла для обучения по тайлам (опционально).
            tile_stride: Шаг между тайлами: пиксели или доля в (0, 1] от
                         tile_size; по умолчанию tile_size * 3 // 4.
            tile_mode: 'random' - случайные кропы target size на эпоху (по умолчанию),
                       'grid' - сетка перекрывающихся тайлов.
            crops_per_page: Число кропов на страницу в режиме 'random'.
            positive_crop_prob: Вероятность того, что центр кропа берётся из GT-бабла.
            crop_seed: Seed генерации кропов.
            min_pixels_threshold: Минимум positive-пикселей для positive-кропа.
        """
        self.samples = samples
        self.augmentation = augmentation
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.tile_mode = tile_mode if tile_size else None
        if self.tile_mode not in (None, "random", "grid"):
            raise ValueError(f"tile_mode должен быть 'random' или 'grid', получен {tile_mode}")
        self.crops_per_page = crops_per_page
        self.positive_crop_prob = positive_crop_prob
        self.crop_seed = crop_seed
        self.min_pixels_threshold = min_pixels_threshold
        if self.tile_mode == "random":
            self.crops, self.crop_positive = _build_random_crops(
                self.samples, tile_size, crops_per_page, crop_seed, 0,
                min_pixels_threshold, positive_crop_prob)
            self.tile_counts = [crops_per_page] * len(self.samples)
            self.tile_samples = self.crops
        else:
            self.crops, self.crop_positive = None, None
            self.tile_samples, self.tile_counts = _build_tile_samples(self.samples, tile_size, tile_stride)

    def __len__(self):
        return len(self.tile_samples)

    def set_epoch(self, epoch: int):
        """Перегенерирует случайные кропы для указанной эпохи (только tile_mode='random')."""
        if self.tile_mode != "random":
            return
        self.crops, self.crop_positive = _build_random_crops(
            self.samples, self.tile_size, self.crops_per_page, self.crop_seed, epoch,
            self.min_pixels_threshold, self.positive_crop_prob)
        self.tile_samples = self.crops

    def __getitem__(self, idx):
        if self.tile_mode == "random":
            img_path, mask_path, y0, x0 = self.crops[idx]
        else:
            img_path, mask_path, y0, x0 = self.tile_samples[idx]

        # Чтение изображения
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Чтение маски
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {mask_path}")

        # Вырезка тайла в нативном масштабе (с дополнением, если окно выходит за край)
        if self.tile_size:
            image = crop_tile_padded(image, y0, x0, self.tile_size, 0)
            mask = crop_tile_padded(mask, y0, x0, self.tile_size, 0)

        # Нормализация маски к 0/1 (float32)
        mask = (mask > 127).astype(np.float32)

        return _prepare_sample(image, mask, self.augmentation)


def create_weighted_sampler(dataset: MultiDirsDatasetFromSamples,
                            min_pixels_threshold: int = 10,
                            positive_weight: float = 5.0) -> WeightedRandomSampler:
    """
    Создаёт WeightedRandomSampler для балансировки классов.

    Args:
        dataset: Датасет с сэмплами
        min_pixels_threshold: Порог для определения positive-класса
        positive_weight: Вес для positive-классов (negative получает вес 1.0)

    Returns:
        WeightedRandomSampler
    """
    if getattr(dataset, 'tile_mode', None) == 'random':
        print(f"WeightedSampler: random-crop mode, positive_weight={positive_weight}")
        return CropWeightedSampler(dataset, positive_weight=positive_weight)

    weights = []
    positive_count = 0
    negative_count = 0

    tile_counts = getattr(dataset, 'tile_counts', None)
    for pair_idx, (_img_path, mask_path) in enumerate(dataset.samples):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            num_pixels = np.sum(mask > 127)
            # Для тайловых датасетов вес пары повторяется по числу её тайлов,
            # чтобы длина weights совпадала с len(dataset)
            count = tile_counts[pair_idx] if tile_counts is not None else 1
            if num_pixels >= min_pixels_threshold:
                weights.extend([positive_weight] * count)
                positive_count += 1
            else:
                weights.extend([1.0] * count)
                negative_count += 1

    print(f"WeightedSampler: positive={positive_count}, negative={negative_count}, "
          f"weight ratio={positive_weight}:1")

    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    return sampler


def create_train_val_datasets_from_multiple_dirs(
        img_dirs: list[str],
        mask_dirs: list[str],
        train_ratio: float = 0.8,
        seed: int = 42,
        train_augmentation=None,
        val_augmentation=None,
        mask_suffix: str | list[str] = "",
        stratify_by_mask: bool = False,
        min_pixels_threshold: int = 10,
        tile_size: int = None,
        tile_stride: int | float | None = None,
        tile_mode: str = "random",
        crops_per_page: int = 1,
        positive_crop_prob: float = 0.5,
        crop_seed: int = None
) -> tuple[MultiDirsDatasetFromSamples, MultiDirsDatasetFromSamples]:
    """
    Создаёт тренировочный и валидационный датасеты из нескольких папок с изображениями и масками.
    Поддерживает стратификацию по наличию объектов в маске.

    Args:
        img_dirs: Список путей к папкам с оригинальными изображениями
        mask_dirs: Список путей к папкам с масками
        train_ratio: Доля данных для тренировки (по умолчанию 0.8)
        seed: Seed для воспроизводимости разбиения
        train_augmentation: Функция аугментации для train-датасета
        val_augmentation: Функция аугментации для val-датасета
        mask_suffix: Постфикс для имени файла маски (str или list[str]).
                     Например, "_mask" или ["_mask", "_seg", ""]
        stratify_by_mask: Если True, выполняет стратификацию по наличию объектов в маске
        min_pixels_threshold: Минимальное количество пикселей в маске для считания сэмпла positive
        tile_mode: 'random' - случайные кропы на эпоху (по умолчанию), 'grid' - сетка тайлов.
        crops_per_page: Число кропов на страницу в режиме 'random'.
        positive_crop_prob: Вероятность того, что центр кропа берётся из GT-бабла.
        crop_seed: Seed генерации кропов; по умолчанию seed.

    Returns:
        Кортеж (train_dataset, val_dataset)
    """
    if len(img_dirs) != len(mask_dirs):
        raise ValueError(f"Количество папок с изображениями ({len(img_dirs)}) "
                         f"не совпадает с количеством папок с масками ({len(mask_dirs)})")

    # Нормализуем суффиксы к списку
    mask_suffixes = _normalize_mask_suffix(mask_suffix)

    # Собираем все валидные пары из всех папок
    all_samples = []  # Список кортежей (img_path, mask_path)
    missing_count = 0

    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')

    for img_dir, mask_dir in zip(img_dirs, mask_dirs, strict=False):
        if not os.path.exists(img_dir):
            print(f"Предупреждение: Папка {img_dir} не существует, пропускаем")
            continue
        if not os.path.exists(mask_dir):
            print(f"Предупреждение: Папка {mask_dir} не существует, пропускаем")
            continue

        # Получаем список всех изображений в текущей папке
        all_imgs = [f for f in os.listdir(img_dir) if f.lower().endswith(valid_extensions)]

        for img_name in all_imgs:
            name_without_ext = os.path.splitext(img_name)[0]
            # Ищем маску с любым из указанных суффиксов
            mask_path = _find_mask_file(mask_dir, name_without_ext, mask_suffixes)

            if mask_path:
                img_path = os.path.join(img_dir, img_name)
                all_samples.append((img_path, mask_path))
            else:
                missing_count += 1

    print(f"Found {len(all_samples)} valid pairs across all directories. "
          f"Skipped {missing_count} images due to missing masks.")

    if len(all_samples) == 0:
        raise ValueError("No valid image-mask pairs found! Check paths and file extensions.")

    # Стратификация по маскам (если включена)
    if stratify_by_mask:
        print(f"Выполняется стратификация с порогом {min_pixels_threshold} пикселей...")

        # Разделяем сэмплы на positive и negative
        positive_samples = []
        negative_samples = []

        for img_path, mask_path in all_samples:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                num_pixels = np.sum(mask > 127)
                if num_pixels >= min_pixels_threshold:
                    positive_samples.append((img_path, mask_path))
                else:
                    negative_samples.append((img_path, mask_path))

        print(f"Positive samples (>= {min_pixels_threshold} pixels): {len(positive_samples)}")
        print(f"Negative samples (< {min_pixels_threshold} pixels): {len(negative_samples)}")

        # Перемешиваем отдельно positive и negative
        random.seed(seed)
        random.shuffle(positive_samples)
        random.shuffle(negative_samples)

        # Рассчитываем split для каждого класса
        pos_split_idx = int(len(positive_samples) * train_ratio)
        neg_split_idx = int(len(negative_samples) * train_ratio)

        train_positive = positive_samples[:pos_split_idx]
        val_positive = positive_samples[pos_split_idx:]

        train_negative = negative_samples[:neg_split_idx]
        val_negative = negative_samples[neg_split_idx:]

        # Объединяем и перемешиваем
        train_samples = train_positive + train_negative
        val_samples = val_positive + val_negative

        random.shuffle(train_samples)
        random.shuffle(val_samples)

        print("После стратификации:")
        print(f"  Train: {len(train_samples)} (positive: {len(train_positive)}, "
              f"negative: {len(train_negative)})")
        print(f"  Val: {len(val_samples)} (positive: {len(val_positive)}, negative: {len(val_negative)})")

    else:
        # Обычный случайный split без стратификации
        random.seed(seed)
        random.shuffle(all_samples)

        split_idx = int(len(all_samples) * train_ratio)
        train_samples = all_samples[:split_idx]
        val_samples = all_samples[split_idx:]

        print(f"Train samples: {len(train_samples)}, Val samples: {len(val_samples)}")

    train_dataset = MultiDirsDatasetFromSamples(
        samples=train_samples,
        augmentation=train_augmentation,
        tile_size=tile_size,
        tile_stride=tile_stride,
        tile_mode=tile_mode,
        crops_per_page=crops_per_page,
        positive_crop_prob=positive_crop_prob,
        crop_seed=seed if crop_seed is None else crop_seed,
        min_pixels_threshold=min_pixels_threshold
    )

    val_dataset = MultiDirsDatasetFromSamples(
        samples=val_samples,
        augmentation=val_augmentation,
        tile_size=tile_size,
        tile_stride=tile_stride,
        tile_mode=tile_mode,
        crops_per_page=crops_per_page,
        positive_crop_prob=positive_crop_prob,
        crop_seed=seed if crop_seed is None else crop_seed,
        min_pixels_threshold=min_pixels_threshold
    )

    return train_dataset, val_dataset


def _normalize_mask_suffix(mask_suffix):
    """Нормализует mask_suffix к списку строк."""
    if isinstance(mask_suffix, str):
        return [mask_suffix] if mask_suffix else [""]
    elif isinstance(mask_suffix, (list, tuple)):
        return list(mask_suffix) if mask_suffix else [""]
    else:
        raise ValueError(f"mask_suffix должен быть str или list[str], получен {type(mask_suffix)}")


def _find_mask_file(mask_dir: str, base_name: str, mask_suffixes: list[str]) -> str | None:
    """
    Ищет файл маски в директории по базовому имени и списку суффиксов.
    Возвращает путь к первой найденной маске или None.
    """
    for suffix in mask_suffixes:
        mask_name = f"{base_name}{suffix}.png"
        mask_path = os.path.join(mask_dir, mask_name)
        if os.path.exists(mask_path):
            return mask_path
    return None
