"""Тесты автоопределения формата данных («кинул папку»)."""
import cv2
import numpy as np
import pytest

import lazyvision as lv
from lazyvision.data import DataSpec, detect_data


def _write_img(path, size=16):
    rng = np.random.default_rng(abs(hash(str(path))) % 2**32)
    img = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


@pytest.fixture
def image_folder(tmp_path):
    """root/<class>/*.png — ImageFolder."""
    root = tmp_path / "data"
    for cls in ("cats", "dogs"):
        (root / cls).mkdir(parents=True)
        for i in range(2):
            _write_img(root / cls / f"{cls}_{i}.png")
    return root


@pytest.fixture
def seg_suffix(tmp_path):
    """root/img.png + root/img_mask.png — маски суффиксом."""
    root = tmp_path / "data"
    root.mkdir()
    for i in range(2):
        _write_img(root / f"img_{i}.png")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 255
        cv2.imwrite(str(root / f"img_{i}_mask.png"), mask)
    return root


@pytest.fixture
def seg_dirs(tmp_path):
    """root/imgs/ + root/masks/ — маски в подпапке."""
    (tmp_path / "imgs").mkdir()
    (tmp_path / "masks").mkdir()
    for i in range(2):
        _write_img(tmp_path / "imgs" / f"img_{i}.png")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 255
        cv2.imwrite(str(tmp_path / "masks" / f"img_{i}.png"), mask)
    return tmp_path


def test_detect_image_folder(image_folder):
    spec = detect_data(image_folder)
    assert isinstance(spec, DataSpec)
    assert spec.task == "classification"
    assert spec.format == "image_folder"
    assert spec.params["train_dir"] == image_folder


def test_detect_seg_suffix(seg_suffix):
    spec = detect_data(seg_suffix)
    assert spec.task == "segmentation"
    assert spec.format == "img_mask_suffix"
    assert spec.params["mask_suffix"] == "_mask"
    assert spec.params["train_img_dirs"] == [seg_suffix]
    assert spec.params["train_mask_dirs"] == [seg_suffix]


def test_detect_seg_dirs(seg_dirs):
    spec = detect_data(seg_dirs)
    assert spec.task == "segmentation"
    assert spec.format == "img_mask_dirs"
    assert spec.params["train_img_dirs"] == [seg_dirs / "imgs"]
    assert spec.params["train_mask_dirs"] == [seg_dirs / "masks"]


@pytest.fixture
def seg_dirs_suffixed(tmp_path):
    """root/imgs/ + root/masks/ с суффиксом масок (img_1_mask.png)."""
    (tmp_path / "imgs").mkdir()
    (tmp_path / "masks").mkdir()
    for i in range(2):
        _write_img(tmp_path / "imgs" / f"img_{i}.png")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 255
        cv2.imwrite(str(tmp_path / "masks" / f"img_{i}_mask.png"), mask)
    return tmp_path


def test_detect_seg_dirs_suffixed_mask_suffix(seg_dirs_suffixed):
    """Регрессия: imgs/ + masks/ с суффиксом _mask — суффикс определяется,
    иначе collect_pairs не находит ни одной пары (падало на demo_data)."""
    spec = detect_data(seg_dirs_suffixed)
    assert spec.task == "segmentation"
    assert spec.format == "img_mask_dirs"
    assert spec.params["mask_suffix"] == "_mask"

    import torch.nn as nn

    @lv.register_model("regress_tiny_conv_dirs")
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    net = lv.train(data=str(seg_dirs_suffixed), model="regress_tiny_conv_dirs",
                   loss="dice_bce", image_size=(16, 16), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net, lv.SegmentationNet)
    assert net.mask_suffix == "_mask"


def test_find_mask_file_non_png_extension(tmp_path):
    """Регрессия: маски .jpg/.bmp/.tif находятся наравне с .png."""
    from lazyvision.ml.datasets.pairing import collect_pairs, find_mask_file

    imgs = tmp_path / "imgs"
    masks = tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    for i, ext in enumerate((".jpg", ".bmp", ".tif")):
        _write_img(imgs / f"img_{i}{ext}")
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 255
        cv2.imwrite(str(masks / f"img_{i}{ext}"), mask)

    assert find_mask_file(str(masks), "img_0", [""]) is not None  # .jpg
    pairs, missing = collect_pairs([str(imgs)], [str(masks)], [""])
    assert len(pairs) == 3
    assert missing == 0


def test_detect_unknown_format(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        detect_data(empty)


def test_detect_missing_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        detect_data(tmp_path / "nope")


def test_train_with_data_folder_classification(image_folder):
    """lv.train(data=...) — ImageFolder определяется и обучается автоматически."""
    net = lv.train(data=str(image_folder), model="mobilenet_v3_small",
                    image_size=(16, 16), epochs=1, batch_size=2,
                    device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net, lv.ClassificationNet)
    assert net.classes == ["cats", "dogs"]


def test_train_with_data_folder_segmentation(seg_suffix, tmp_path):
    """lv.train(data=...) — img+mask суффиксом определяется как сегментация."""
    import torch.nn as nn

    @lv.register_model("proto_tiny_conv")
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    net = lv.train(data=str(seg_suffix), model="proto_tiny_conv", loss="dice_bce",
                    image_size=(16, 16), epochs=1, batch_size=2,
                    device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net, lv.SegmentationNet)
    assert net.mask_suffix == "_mask"
