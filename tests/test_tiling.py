import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

from fast_ml_tools import LazyNet
from fast_ml_tools.ml.datasets.multi_dirs import (MultiDirsDataset,
                                                  CropWeightedSampler,
                                                  create_train_val_datasets_from_multiple_dirs,
                                                  create_weighted_sampler)
from fast_ml_tools.ml.utils.tiling import (compute_tile_starts,
                                           crop_tile_padded,
                                           resolve_stride,
                                           split_into_tiles,
                                           stitch_tiles,
                                           tiled_predict_probs)


class TinyConv3ch(nn.Module):
    """Фиктивная модель: (B, 3, H, W) -> (B, 1, H, W)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 1, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class TinyConv1ch(nn.Module):
    """Фиктивная модель: (B, 1, H, W) -> (B, 1, H, W)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


def _make_dataset_dir(tmp_path):
    """Создаёт tmp-папки с 2 парами изображение-маска 300x200."""
    img_dir = tmp_path / 'imgs'
    mask_dir = tmp_path / 'masks'
    img_dir.mkdir()
    mask_dir.mkdir()
    rng = np.random.default_rng(42)
    for i in range(2):
        h, w = 300, 200
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[50:150, 40:160] = 255
        cv2.imwrite(str(img_dir / f'page_{i}.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(mask_dir / f'page_{i}_mask.png'), mask)
    return str(img_dir), str(mask_dir)


def test_compute_tile_starts_covers_all_pixels():
    for (h, w) in [(512, 512), (1828, 1280), (100, 100), (300, 700)]:
        for tile in (128, 512):
            for stride in (tile, tile * 3 // 4, tile // 2):
                starts = compute_tile_starts((h, w), tile, stride)
                cover = np.zeros((h, w), dtype=int)
                for (y0, x0) in starts:
                    cover[y0:y0 + tile, x0:x0 + tile] += 1
                assert cover.min() >= 1
                for (y0, x0) in starts:
                    assert 0 <= y0 <= h - min(tile, h)
                    assert 0 <= x0 <= w - min(tile, w)


def test_compute_tile_starts_rejects_bad_params():
    with pytest.raises(ValueError):
        compute_tile_starts((512, 512), 512, 513)
    with pytest.raises(ValueError):
        compute_tile_starts((512, 512), 0, 1)


def test_split_into_tiles_shapes_and_padding():
    img = np.zeros((700, 1828, 3), dtype=np.uint8)
    tiles, coords = split_into_tiles(img, 512, 384)
    assert all(t.shape == (512, 512, 3) for t in tiles)

    small = np.zeros((100, 100, 3), dtype=np.uint8)
    tiles, coords = split_into_tiles(small, 512, 384)
    assert coords == [(0, 0)]
    assert tiles[0].shape == (512, 512, 3)
    assert tiles[0][100:, :].sum() == 0  # дополненная часть


def test_stitch_tiles_averages_overlap():
    tile_size = 2
    coords = compute_tile_starts((3, 3), tile_size, 1)  # [(0,0), (0,1), (1,0), (1,1)]
    probs = [np.full((tile_size, tile_size), float(v)) for v in range(len(coords))]
    stitched = stitch_tiles(probs, coords, (3, 3), tile_size)

    # независимое накопление
    acc = np.zeros((3, 3))
    cnt = np.zeros((3, 3))
    for p, (y0, x0) in zip(probs, coords):
        acc[y0:y0 + tile_size, x0:x0 + tile_size] += p
        cnt[y0:y0 + tile_size, x0:x0 + tile_size] += 1
    assert np.allclose(stitched, acc / cnt)
    assert stitched.shape == (3, 3)


def test_stitch_tiles_max_mode():
    tile_size = 2
    coords = compute_tile_starts((3, 3), tile_size, 1)  # [(0,0), (0,1), (1,0), (1,1)]
    probs = [np.full((tile_size, tile_size), float(v)) for v in range(len(coords))]
    stitched = stitch_tiles(probs, coords, (3, 3), tile_size, mode="max")

    # независимое накопление: максимум в зонах перекрытия
    acc = np.zeros((3, 3))
    for p, (y0, x0) in zip(probs, coords):
        acc[y0:y0 + tile_size, x0:x0 + tile_size] = np.maximum(
            acc[y0:y0 + tile_size, x0:x0 + tile_size], p)
    assert np.allclose(stitched, acc)
    assert stitched.dtype == np.float32


def test_stitch_tiles_rejects_bad_mode():
    with pytest.raises(ValueError):
        stitch_tiles([], [], (4, 4), 2, mode="median")


def test_split_into_tiles_pad_value():
    small = np.zeros((100, 100, 3), dtype=np.uint8)
    tiles, coords = split_into_tiles(small, 512, 384, pad_value=255)
    assert coords == [(0, 0)]
    assert tiles[0].shape == (512, 512, 3)
    assert tiles[0][100:, :].min() == 255   # дополненная часть белая
    assert tiles[0][:100, :100].max() == 0  # исходное содержимое чёрное


def test_tiled_predict_probs_stitch_mode_and_pad_value():
    torch.manual_seed(0)
    model = TinyConv3ch().eval()
    # Высота 24 < tile_size 32 -> краевой тайл гарантированно дополняется
    img = np.random.default_rng(3).integers(0, 255, (24, 96, 3), dtype=np.uint8)
    kwargs = dict(tile_size=32, stride=16, device=torch.device('cpu'))
    mean_mode = tiled_predict_probs(model, img, **kwargs)
    max_mode = tiled_predict_probs(model, img, stitch_mode="max", **kwargs)
    assert mean_mode.shape == max_mode.shape == (24, 96)
    # попиксельно max >= mean
    assert np.all(max_mode >= mean_mode - 1e-6)

    # pad_value влияет на результат (краевой тайл дополняется иначе)
    pad255 = tiled_predict_probs(model, img, pad_value=255, **kwargs)
    assert not np.allclose(mean_mode, pad255)

    with pytest.raises(ValueError):
        tiled_predict_probs(model, img, stitch_mode="median", **kwargs)


def test_lazynet_tile_stitch_mode_validation():
    with pytest.raises(ValueError):
        LazyNet(tile_stitch_mode="median")


def test_tiled_predict_probs_matches_manual_3ch():
    torch.manual_seed(0)
    model = TinyConv3ch().eval()
    img = np.random.default_rng(1).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    tile_size, stride = 32, 16
    got = tiled_predict_probs(model, img, tile_size=tile_size, stride=stride,
                              device=torch.device('cpu'))
    assert got.shape == (64, 96)
    assert got.min() >= 0.0 and got.max() <= 1.0

    # вручную: те же тайлы, та же модель, усреднение в перекрытиях
    tiles, coords = split_into_tiles(img, tile_size, stride)
    acc = np.zeros((64, 96))
    cnt = np.zeros((64, 96))
    with torch.no_grad():
        batch = torch.from_numpy(
            np.stack([t.astype(np.float32) / 255 for t in tiles]).transpose(0, 3, 1, 2))
        out = torch.sigmoid(model(batch)).squeeze(1).numpy()
    for p, (y0, x0) in zip(out, coords):
        acc[y0:y0 + tile_size, x0:x0 + tile_size] += p
        cnt[y0:y0 + tile_size, x0:x0 + tile_size] += 1
    assert np.allclose(got, acc / cnt, atol=1e-6)


def test_tiled_predict_probs_1ch_gray():
    torch.manual_seed(0)
    model = TinyConv1ch().eval()
    img = np.random.default_rng(2).integers(0, 255, (48, 48), dtype=np.uint8)
    got = tiled_predict_probs(model, img, tile_size=48, stride=48, device=torch.device('cpu'))
    assert got.shape == (48, 48)


def test_multi_dirs_dataset_tiling(tmp_path):
    img_dir, mask_dir = _make_dataset_dir(tmp_path)
    ds_plain = MultiDirsDataset([img_dir], [mask_dir], mask_suffix='_mask')
    assert len(ds_plain) == 2

    ds = MultiDirsDataset([img_dir], [mask_dir], mask_suffix='_mask',
                          tile_size=128, tile_stride=96, tile_mode='grid')
    # старты для 300: [0, 96, 172]; для 200: [0, 72] -> 6 тайлов на пару
    assert len(ds) == 12
    image, mask = ds[0]
    assert image.shape == (3, 128, 128)
    assert mask.shape == (1, 128, 128)
    assert set(np.unique(mask.numpy()).tolist()) <= {0.0, 1.0}

    # содержимое тайла равно кропу полного изображения
    img_path, mask_path, y0, x0 = ds.tile_samples[0]
    full = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    expected = crop_tile_padded(full, y0, x0, 128, 0).astype(np.float32) / 255.0
    assert np.allclose(image.numpy().transpose(1, 2, 0), expected)


def test_weighted_sampler_tiled_lengths_match(tmp_path):
    img_dir, mask_dir = _make_dataset_dir(tmp_path)
    ds = MultiDirsDataset([img_dir], [mask_dir], mask_suffix='_mask',
                          tile_size=128, tile_stride=96, tile_mode='grid')
    sampler = create_weighted_sampler(ds)
    assert len(sampler.weights) == len(ds)


def test_create_train_val_datasets_tiled(tmp_path):
    img_dir, mask_dir = _make_dataset_dir(tmp_path)
    train_ds, val_ds = create_train_val_datasets_from_multiple_dirs(
        [img_dir], [mask_dir], mask_suffix='_mask',
        train_ratio=0.5, tile_size=128, tile_stride=96, tile_mode='grid',
    )
    assert len(train_ds) + len(val_ds) == 12
    image, mask = train_ds[0]
    assert image.shape == (3, 128, 128)


def test_lazy_net_predict_tiled_shapes():
    torch.manual_seed(0)
    model = TinyConv3ch()
    net = LazyNet(model=model, tile_size=64, tile_stride=48, verbose=False)
    img = np.random.default_rng(3).integers(0, 255, (200, 150, 3), dtype=np.uint8)

    binary, prob, size = net._predict_mask(img, threshold=0.5, return_probabilities=True)
    assert size == (150, 200)
    assert prob.shape == (200, 150)  # нативный масштаб, без ресайза
    assert binary.shape == (200, 150)
    assert set(np.unique(binary).tolist()) <= {0, 1}

    got = tiled_predict_probs(model, img, tile_size=64, stride=48, device=net.device,
                              mean=net._tiled_mean, std=net._tiled_std)
    assert np.allclose(prob, got, atol=1e-6)


def test_lazy_net_predict_folder_tiled(tmp_path):
    torch.manual_seed(0)
    model = TinyConv3ch()
    net = LazyNet(model=model, tile_size=64, tile_stride=48, verbose=False)

    in_dir = tmp_path / 'in'
    in_dir.mkdir()
    img = np.random.default_rng(4).integers(0, 255, (200, 150, 3), dtype=np.uint8)
    cv2.imwrite(str(in_dir / 'page.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    out_dir = tmp_path / 'out'
    net.predict_folder(str(in_dir), str(out_dir), threshold=0.5,
                       save_masks=True, save_concat=False, save_overlay=False,
                       batch_size=1, num_workers=0, save_workers=1, use_tiling=True)

    mask_path = out_dir / 'masks' / 'page_mask.png'
    assert mask_path.exists()
    saved = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert saved.shape == (200, 150)


def test_lazy_net_predict_whole_page_3ch():
    """Регрессия: whole-page путь для модели без encoder stem (без тайлинга)."""
    torch.manual_seed(0)
    model = TinyConv3ch()
    net = LazyNet(model=model, verbose=False)
    img = np.random.default_rng(5).integers(0, 255, (200, 150, 3), dtype=np.uint8)

    binary, prob, size = net._predict_mask(img, return_probabilities=True)
    assert net.tile_size is None
    assert size == (150, 200)
    assert prob.shape == (200, 150)
    assert binary.shape == (200, 150)


def test_stride_fraction():
    """tile_stride как доля от tile_size: 0.75 эквивалентен 192 px при тайле 256."""
    assert resolve_stride(256, None) == 192
    assert resolve_stride(256, 0.75) == 192
    assert resolve_stride(256, 0.5) == 128
    assert resolve_stride(256, 192) == 192
    assert compute_tile_starts((640, 640), 256, 0.75) == compute_tile_starts((640, 640), 256, 192)
    starts = compute_tile_starts((640, 640), 256, 0.5)
    assert len(starts) == 16
    assert (0, 128) in starts and (128, 0) in starts

    torch.manual_seed(0)
    model = TinyConv3ch()
    img = np.random.default_rng(3).integers(0, 255, (640, 640, 3), dtype=np.uint8)
    probs_frac = tiled_predict_probs(model, img, 256, 0.75, batch_size=8)
    probs_px = tiled_predict_probs(model, img, 256, 192, batch_size=8)
    assert np.allclose(probs_frac, probs_px)


def test_random_crop_mode(tmp_path):
    """Режим 'random': len = страницы * crops_per_page, нативный масштаб, set_epoch меняет кропы."""
    img_dir, mask_dir = _make_dataset_dir(tmp_path)
    ds = MultiDirsDataset(img_dirs=[img_dir], mask_dirs=[mask_dir], mask_suffix="_mask",
                          tile_size=256, tile_mode="random", crops_per_page=3, crop_seed=7)
    assert ds.tile_mode == "random"
    assert len(ds) == 6
    crops0 = list(ds.crops)
    ds.set_epoch(1)
    assert ds.crops != crops0  # кропы перегенерированы под новую эпоху
    image, mask = ds[0]
    assert image.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert any(ds.crop_positive)  # поз-aware сэмплинг даёт positive-кропы

    sampler = create_weighted_sampler(ds, positive_weight=5.0)
    assert isinstance(sampler, CropWeightedSampler)
    assert len(sampler) == len(ds)
    assert len(list(iter(sampler))) == len(ds)

    # По умолчанию tile_mode='random'
    ds_def = MultiDirsDataset(img_dirs=[img_dir], mask_dirs=[mask_dir], mask_suffix="_mask", tile_size=256)
    assert ds_def.tile_mode == "random"
    assert len(ds_def) == 2


def test_random_crop_mode_grid_optional(tmp_path):
    """tile_mode='grid' сохраняет прежнее поведение сетки тайлов."""
    img_dir, mask_dir = _make_dataset_dir(tmp_path)
    ds = MultiDirsDataset(img_dirs=[img_dir], mask_dirs=[mask_dir], mask_suffix="_mask",
                          tile_size=256, tile_mode="grid")
    assert ds.tile_mode == "grid"
    assert len(ds) == 4  # 2 тайла на страницу 300x200 при шаге 192
    image, mask = ds[0]
    assert image.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    sampler = create_weighted_sampler(ds, positive_weight=5.0)
    assert not isinstance(sampler, CropWeightedSampler)
    assert len(list(iter(sampler))) == len(ds)


def test_tiled_predict_probs_normalization():
    """mean/std в tiled_predict_probs эквивалентны ручной нормализации тайлов."""
    torch.manual_seed(0)
    model = TinyConv3ch()
    img = np.random.default_rng(5).integers(0, 255, (300, 200, 3), dtype=np.uint8)
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    p_norm = tiled_predict_probs(model, img, 256, 0.75, batch_size=8, mean=mean, std=std)

    tiles, coords = split_into_tiles(img, 256, 0.75)
    mean_t = torch.tensor(mean).view(3, 1, 1)
    std_t = torch.tensor(std).view(3, 1, 1)
    probs = []
    with torch.no_grad():
        for t in tiles:
            x = torch.from_numpy(t.astype(np.float32) / 255.0).permute(2, 0, 1)
            x = (x - mean_t) / std_t
            probs.append(torch.sigmoid(model(x[None])).squeeze().numpy())
    p_manual = stitch_tiles(probs, coords, img.shape[:2], 256)
    assert np.allclose(p_norm, p_manual)

    with pytest.raises(ValueError):
        tiled_predict_probs(model, img, 256, 0.75, mean=mean)


def test_norm_from_augmentation():
    """_norm_from_augmentation достаёт mean/std из val-пайплайна manga-аугментаций."""
    from fast_ml_tools.lazy.lazy import _norm_from_augmentation
    from fast_ml_tools.ml.augmentations import get_manga_panel_bubble_augmentation

    aug = get_manga_panel_bubble_augmentation(phase='valid', size=(640, 640))
    mean, std = _norm_from_augmentation(aug)
    assert mean == [0.485]
    assert std == [0.229]
    assert _norm_from_augmentation(None) == (None, None)