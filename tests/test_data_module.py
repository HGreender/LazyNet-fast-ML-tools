"""Тесты модулей данных (DataModule) и выбора аугментаций.

``DataModule`` унифицирует построение датасетов/лоадеров для сегментации и
классификации: обёртки задач (``SegmentationNet``, ``ClassificationNet``) делегируют
данные модулю и собирают только модель/оптимизатор/Engine. Здесь проверяется,
что модули работают автономно, ``resolve_augmentation`` корректно выбирает
пайплайн под каналы модели, а обёртки делегируют атрибуты данных модулю.
"""
import cv2
import numpy as np
import pytest
import torch.nn as nn

from fast_ml_tools.data_module import (
    ClassificationDataModule,
    DataModule,
    SegmentationDataModule,
)
from fast_ml_tools.ml.augmentations import (
    get_grayscale_imagenet_augmentation,
    get_imagenet_encoder_augmentation,
)
from fast_ml_tools.tasks.classification import ClassificationNet
from fast_ml_tools.tasks.segmentation import SegmentationNet
from fast_ml_tools.tasks.segmentation.augmentations import resolve_augmentation

# ---------------------------------------------------------------------------
# Синтетические данные
# ---------------------------------------------------------------------------

def _make_seg_data(tmp_path, n=4, size=(64, 64)):
    """Пара RGB-изображений с масками (половина — негативы, половина — позитивы)."""
    img_dir = tmp_path / "imgs"
    mask_dir = tmp_path / "masks"
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(42)
    for i in range(n):
        img = rng.integers(0, 60, (*size, 3), dtype=np.uint8)
        mask = np.zeros(size, dtype=np.uint8)
        if i % 2 == 0:
            mask[10:-10, 10:-10] = 255
        cv2.imwrite(str(img_dir / f"img_{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f"img_{i}_mask.png"), mask)
    return str(img_dir), str(mask_dir)


def _make_cls_data(tmp_path, classes=("cats", "dogs"), n=4, size=(32, 32)):
    """ImageFolder-подобные папки: root/<class_name>/*.png."""
    root = tmp_path / "cls"
    rng = np.random.default_rng(0)
    for cls in classes:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True)
        for i in range(n):
            img = rng.integers(0, 255, (*size, 3), dtype=np.uint8)
            cv2.imwrite(str(cls_dir / f"{cls}_{i}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return str(root)


def _seg_kwargs(img_dir, mask_dir, **overrides):
    """Полный набор kwargs для SegmentationDataModule (с переопределениями)."""
    kw = dict(
        train_img_dirs=[img_dir], train_mask_dirs=[mask_dir],
        val_img_dirs=None, val_mask_dirs=None,
        mask_suffix="_mask", train_ratio=0.75, seed=42,
        train_augmentation=get_imagenet_encoder_augmentation(phase='train', size=(64, 64)),
        val_augmentation=get_imagenet_encoder_augmentation(phase='valid', size=(64, 64)),
        tile_size=None, tile_stride=None, tile_mode="random",
        crops_per_page=1, positive_crop_prob=0.5,
        stratify_by_mask=False, min_pixels_threshold=10, positive_weight=1.0,
        batch_size=2, num_workers=0,
    )
    kw.update(overrides)
    return kw


# ---------------------------------------------------------------------------
# Базовый контракт
# ---------------------------------------------------------------------------

def test_data_module_is_base():
    assert issubclass(SegmentationDataModule, DataModule)
    assert issubclass(ClassificationDataModule, DataModule)


# ---------------------------------------------------------------------------
# SegmentationDataModule
# ---------------------------------------------------------------------------

def test_segmentation_data_module_builds_loaders(tmp_path):
    img_dir, mask_dir = _make_seg_data(tmp_path)
    dm = SegmentationDataModule(**_seg_kwargs(img_dir, mask_dir))
    assert dm.train_loader is not None
    assert dm.val_loader is not None
    assert dm.train_dataset is not None
    assert dm.val_dataset is not None
    # одиночный сэмпл из датасета: (image, mask), image — RGB (C,H,W)
    image, mask = dm.train_dataset[0]
    assert image.shape[0] == 3  # RGB-каналы
    assert mask is not None
    # батч из лоадера доступен
    batch = next(iter(dm.train_loader))
    assert len(batch) == 2


def test_segmentation_data_module_no_data():
    """Без данных (режим инференса) — лоадеры и датасеты остаются None."""
    dm = SegmentationDataModule(**_seg_kwargs(None, None,
                                              train_img_dirs=None, train_mask_dirs=None))
    assert dm.train_loader is None
    assert dm.val_loader is None
    assert dm.train_dataset is None
    assert dm.val_dataset is None


def test_segmentation_data_module_mismatch_dirs(tmp_path):
    """Несовпадение числа папок img/mask — понятная ValueError."""
    img_dir, mask_dir = _make_seg_data(tmp_path)
    with pytest.raises(ValueError, match="совпадать"):
        SegmentationDataModule(**_seg_kwargs(img_dir, mask_dir,
                                             train_img_dirs=[img_dir, img_dir]))


# ---------------------------------------------------------------------------
# ClassificationDataModule
# ---------------------------------------------------------------------------

def test_classification_data_module_builds(tmp_path):
    root = _make_cls_data(tmp_path)
    dm = ClassificationDataModule(train_dir=root, val_dir=None,
                                  image_size=(32, 32), batch_size=2, num_workers=0)
    assert dm.classes == ["cats", "dogs"]
    assert dm.train_loader is not None
    assert dm.val_loader is not None  # без val-папки валидация идёт по train
    # одиночный сэмпл из датасета: (image, label), image — RGB-тензор (C,H,W)
    image, label = dm.train_dataset[0]
    assert image.shape[0] == 3  # RGB-каналы
    assert label in (0, 1)
    # батч из лоадера доступен
    batch = next(iter(dm.train_loader))
    assert len(batch) == 2


def test_classification_data_module_no_data():
    dm = ClassificationDataModule(train_dir=None, val_dir=None,
                                  image_size=(32, 32), batch_size=2, num_workers=0)
    assert dm.classes is None
    assert dm.train_loader is None
    assert dm.val_loader is None


# ---------------------------------------------------------------------------
# resolve_augmentation (grayscale-костыль вынесен из конструктора)
# ---------------------------------------------------------------------------

def test_resolve_augmentation_grayscale_for_1ch():
    """1-канальная модель + дефолтная аугментация → grayscale-пайплайн."""
    result = resolve_augmentation(get_imagenet_encoder_augmentation, 1, verbose=False)
    assert result is get_grayscale_imagenet_augmentation


def test_resolve_augmentation_keeps_default_for_3ch():
    """3-канальная модель → дефолтная аугментация без изменений."""
    default = get_imagenet_encoder_augmentation
    assert resolve_augmentation(default, 3, verbose=False) is default


def test_resolve_augmentation_keeps_custom_for_1ch():
    """1-канальная модель, но кастомная аугментация → она не подменяется."""
    def custom_aug(phase, size):
        return None
    assert resolve_augmentation(custom_aug, 1, verbose=False) is custom_aug


# ---------------------------------------------------------------------------
# Делегирование в обёртках задач
# ---------------------------------------------------------------------------

def test_segmentation_net_delegates_to_data_module(tmp_path):
    img_dir, mask_dir = _make_seg_data(tmp_path)
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3, padding=1),
                          nn.Conv2d(8, 1, kernel_size=1))
    net = SegmentationNet(model=model, train_img_dirs=[img_dir], train_mask_dirs=[mask_dir],
                  mask_suffix="_mask", image_size=(64, 64), batch_size=2,
                  device_id=-1, num_workers=0, verbose=False,
                  train_ratio=0.75, stratify_by_mask=False)
    # свойства-делегаты указывают на тот же объект в модуле данных
    assert net.data is not None
    assert net.train_loader is net.data.train_loader
    assert net.val_loader is net.data.val_loader
    assert net.train_dataset is net.data.train_dataset
    assert net.train_dataset is not None


def test_classification_net_delegates_to_data_module(tmp_path):
    root = _make_cls_data(tmp_path)
    net = ClassificationNet(model_name="mobilenet_v3_small", train_dir=root,
                            image_size=(32, 32), batch_size=2, device_id=-1,
                            num_workers=0, verbose=False)
    assert net.data is not None
    assert net.classes is net.data.classes
    assert net.train_loader is net.data.train_loader
    assert net.classes == ["cats", "dogs"]
