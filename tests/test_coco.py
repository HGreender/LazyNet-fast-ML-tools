"""Тесты COCO-формата: автоопределение, рендер масок, обучение из аннотаций.

Синтетический датасет: root/images/*.png + root/annotations.json с
полигонами (2 категории), RLE-аннотацией, bbox-без-сегментации и
ссылкой на отсутствующее изображение.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import lazyvision as lv
from lazyvision.config import TrainConfig
from lazyvision.data import detect_data
from lazyvision.ml.datasets.coco import coco_to_mask_pairs

SIZE = 32


def _write_img(path, seed=0):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _rle_from_mask(mask_bool):
    """Бинарная маска → COCO RLE (pycocotools) — для проверки RLE-ветки."""
    from pycocotools import mask as mask_utils

    rle = mask_utils.encode(np.asfortranarray(mask_bool.astype(np.uint8)))
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("ascii")
    return rle


@pytest.fixture
def coco_folder(tmp_path):
    """root/images/ (4 шт.) + root/annotations.json: полигоны, RLE, bbox, пропуск."""
    root = tmp_path / "coco"
    (root / "images").mkdir(parents=True)
    for i in range(4):
        _write_img(root / "images" / f"img_{i}.png", seed=i)

    # RLE: квадрат [8:24, 8:24] для img_2
    rle_mask = np.zeros((SIZE, SIZE), dtype=bool)
    rle_mask[8:24, 8:24] = True

    ann = {
        "images": [
            {"id": 1, "file_name": "img_0.png", "width": SIZE, "height": SIZE},
            {"id": 2, "file_name": "img_1.png", "width": SIZE, "height": SIZE},
            {"id": 3, "file_name": "img_2.png", "width": SIZE, "height": SIZE},
            {"id": 4, "file_name": "img_3.png", "width": SIZE, "height": SIZE},
            {"id": 5, "file_name": "missing.png", "width": SIZE, "height": SIZE},
        ],
        "categories": [{"id": 1, "name": "dot"}, {"id": 2, "name": "square"}],
        "annotations": [
            # img_0: полигон (квадрат 4..28)
            {"id": 1, "image_id": 1, "category_id": 1,
             "segmentation": [[4, 4, 28, 4, 28, 28, 4, 28]]},
            # img_1: два полигона двух категорий (объединение в одной маске)
            {"id": 2, "image_id": 2, "category_id": 1,
             "segmentation": [[2, 2, 10, 2, 10, 10, 2, 10]]},
            {"id": 3, "image_id": 2, "category_id": 2,
             "segmentation": [[20, 20, 30, 20, 30, 30, 20, 30]]},
            # img_2: RLE
            {"id": 4, "image_id": 3, "category_id": 1, "segmentation": _rle_from_mask(rle_mask)},
            # img_3: bbox без сегментации — должен быть пропущен
            {"id": 5, "image_id": 4, "category_id": 1, "bbox": [1, 1, 8, 8]},
            # ссылка на отсутствующее изображение — пропуск с предупреждением
            {"id": 6, "image_id": 5, "category_id": 2,
             "segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]]},
        ],
    }
    (root / "annotations.json").write_text(json.dumps(ann), encoding="utf-8")
    return root


def _pairs_by_stem(samples):
    return {Path(img).stem: mask for img, mask in samples}


# --- автоопределение ---------------------------------------------------------

def test_detect_coco_folder(coco_folder):
    spec = detect_data(coco_folder)
    assert spec.task == "segmentation"
    assert spec.format == "coco"
    assert spec.params["coco_ann_file"] == coco_folder / "annotations.json"
    assert spec.params["coco_image_dir"] == coco_folder / "images"


def test_coco_prefers_known_json_names(tmp_path):
    """Известные имена (instances_default.json) находятся независимо от порядка обхода."""
    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    _write_img(root / "images" / "a.png")
    (root / "aaa_other.json").write_text(json.dumps({"images": [], "annotations": []}),
                                         encoding="utf-8")
    (root / "instances_default.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8")
    spec = detect_data(root)
    assert spec.params["coco_ann_file"] == root / "instances_default.json"


def test_mask_dirs_take_priority_over_stray_coco(tmp_path):
    """Регрессия приоритетов: imgs/+masks/ важнее случайного COCO JSON в корне."""
    root = tmp_path / "data"
    (root / "imgs").mkdir(parents=True)
    (root / "masks").mkdir()
    _write_img(root / "imgs" / "a.png")
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    cv2.imwrite(str(root / "masks" / "a.png"), mask)
    (root / "annotations.json").write_text(json.dumps({"images": [], "annotations": []}),
                                           encoding="utf-8")
    spec = detect_data(root)
    assert spec.format == "img_mask_dirs"


def test_coco_beats_image_folder(tmp_path):
    """Регрессия приоритетов: images/ + valid/ от Roboflow — COCO, а не 'классификация'."""
    root = tmp_path / "train"
    (root / "images").mkdir(parents=True)
    (root / "valid").mkdir()
    _write_img(root / "images" / "a.png")
    _write_img(root / "images" / "b.png")
    _write_img(root / "valid" / "v.png")
    (root / "_annotations.coco.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8")
    spec = detect_data(root)
    assert spec.format == "coco"
    assert spec.params["coco_image_dir"] == root / "images"


# --- конвертер ----------------------------------------------------------------

def test_coco_to_mask_pairs(coco_folder, tmp_path):
    """Полигоны + RLE → бинарные маски; bbox и отсутствующее изображение пропускаются."""
    out = tmp_path / "masks"
    samples, stats = coco_to_mask_pairs(coco_folder / "annotations.json",
                                        image_dir=coco_folder / "images",
                                        output_dir=out)
    pairs = _pairs_by_stem(samples)
    assert set(pairs) == {"img_0", "img_1", "img_2"}
    assert stats["rendered"] == 3
    assert stats["bbox_only_skipped"] == 1
    assert stats["missing_images"] == 1
    assert stats["masks_dir"] == str(out)

    # полигон: совпадение с эталонным fillPoly
    expected0 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.fillPoly(expected0, [np.array([[4, 4], [28, 4], [28, 28], [4, 28]])], 255)
    m0 = cv2.imread(pairs["img_0"], cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(m0, expected0)

    # два полигона разных категорий — объединение в одной маске
    expected1 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.fillPoly(expected1, [np.array([[2, 2], [10, 2], [10, 10], [2, 10]])], 255)
    cv2.fillPoly(expected1, [np.array([[20, 20], [30, 20], [30, 30], [20, 30]])], 255)
    m1 = cv2.imread(pairs["img_1"], cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(m1, expected1)

    # RLE: точный roundtrip encode/decode
    expected2 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    expected2[8:24, 8:24] = 255
    m2 = cv2.imread(pairs["img_2"], cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(m2, expected2)

    # все маски бинарны и лежат в выходной папке
    for _, mask_path in samples:
        values = np.unique(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE))
        assert set(values.tolist()) <= {0, 255}
        assert Path(mask_path).parent == out


def test_coco_polygon_with_hole(coco_folder, tmp_path):
    """Вложенные контуры одного полигона — «дырки»: зачищаются, а не закрашиваются.

    Плоские списки в ``segmentation`` — независимые полигоны (объединение,
    как в эталонном pycocotools); «дырка» выражается вложенным кольцом
    внутри одного полигона: ``[[outer, hole]]``.
    """
    ann_file = tmp_path / "ann.json"
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    _write_img(img_dir / "h.png")
    ann = {
        "images": [{"id": 1, "file_name": "h.png", "width": SIZE, "height": SIZE}],
        "categories": [{"id": 1, "name": "ring"}],
        "annotations": [{
            "id": 1, "image_id": 1, "category_id": 1,
            # один полигон: внешний квадрат 2..30 с «дыркой» 10..22
            "segmentation": [[[2, 2, 30, 2, 30, 30, 2, 30],
                              [10, 10, 22, 10, 22, 22, 10, 22]]],
        }],
    }
    ann_file.write_text(json.dumps(ann), encoding="utf-8")
    samples, _ = coco_to_mask_pairs(ann_file, image_dir=img_dir,
                                    output_dir=tmp_path / "masks")
    mask = cv2.imread(samples[0][1], cv2.IMREAD_GRAYSCALE)
    assert mask[16, 16] == 0      # внутри «дырки»
    assert mask[5, 5] == 255      # между внешним контуром и «дыркой»
    assert mask[0, 0] == 0        # вне внешнего контура


def test_coco_categories_filter(coco_folder, tmp_path):
    """Фильтр по имени категории: в маску попадают только её аннотации."""
    samples, stats = coco_to_mask_pairs(coco_folder / "annotations.json",
                                        image_dir=coco_folder / "images",
                                        output_dir=tmp_path / "masks",
                                        categories=["square"])
    pairs = _pairs_by_stem(samples)
    # category_id=2 ("square") только у img_1 (второй полигон) и missing.png
    assert set(pairs) == {"img_1"}
    expected = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.fillPoly(expected, [np.array([[20, 20], [30, 20], [30, 30], [20, 30]])], 255)
    assert np.array_equal(cv2.imread(pairs["img_1"], cv2.IMREAD_GRAYSCALE), expected)
    assert stats["categories"] == [2]

    # фильтр по id эквивалентен фильтру по имени (те же изображения)
    samples_by_id, _ = coco_to_mask_pairs(coco_folder / "annotations.json",
                                          image_dir=coco_folder / "images",
                                          output_dir=tmp_path / "masks2",
                                          categories=[2])
    assert set(_pairs_by_stem(samples_by_id)) == set(pairs)

    # неизвестная категория — явная ошибка со списком доступных
    with pytest.raises(ValueError, match="Неизвестная категория"):
        coco_to_mask_pairs(coco_folder / "annotations.json",
                           categories=["nope"])


def test_coco_not_a_coco_file(tmp_path):
    bad = tmp_path / "labelmap.json"
    bad.write_text(json.dumps({"labels": ["a"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="не похож на COCO"):
        coco_to_mask_pairs(bad)


def test_coco_missing_ann_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        coco_to_mask_pairs(tmp_path / "no_such.json")


def test_coco_default_masks_dir_next_to_ann(coco_folder):
    """output_dir не задан — маски рендерятся в <папка_аннотаций>/coco_masks."""
    _, stats = coco_to_mask_pairs(coco_folder / "annotations.json")
    assert stats["masks_dir"] == str(coco_folder / "coco_masks")
    assert (coco_folder / "coco_masks" / "img_0_mask.png").is_file()


# --- интеграция: обучение и конфиг -------------------------------------------

@pytest.fixture
def tiny_coco_model():
    import torch.nn as nn

    # overwrite: имя регистрируется заново на каждый тест (fixture function-scoped)
    @lv.register_model("coco_tiny_unet", overwrite=True)
    def tiny_conv(classes, activation=None):
        n = len(classes) if isinstance(classes, (list, tuple)) else classes
        return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Conv2d(4, n, 1))

    return "coco_tiny_unet"


def test_train_from_coco_folder_autodetect(coco_folder, tmp_path, tiny_coco_model):
    """lv.train(data=<coco-папка>) — COCO определяется и обучается автоматически."""
    net = lv.train(data=str(coco_folder), model=tiny_coco_model, loss="dice_bce",
                   image_size=(SIZE, SIZE), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    assert isinstance(net, lv.SegmentationNet)
    assert net.coco_ann_file == coco_folder / "annotations.json"
    assert net.train_loader is not None and net.val_loader is not None
    # маски отрендерены рядом с аннотациями, суффикс — "_mask"
    assert (coco_folder / "coco_masks" / "img_0_mask.png").is_file()
    assert net.mask_suffix == "_mask"

    net.fit(save_model_path=str(tmp_path / "m.pth"),
            save_logs_path=str(tmp_path / "logs.json"))
    mask = net.predict_image(
        np.random.default_rng(0).integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8))
    assert mask.shape == (SIZE, SIZE)
    assert set(np.unique(mask).tolist()) <= {0, 1}


def test_explicit_coco_ann_file(coco_folder, tmp_path, tiny_coco_model):
    """Явный coco_ann_file без автоопределения — тот же пайплайн."""
    net = lv.train(task="segmentation", model=tiny_coco_model, loss="dice_bce",
                   coco_ann_file=str(coco_folder / "annotations.json"),
                   coco_image_dir=str(coco_folder / "images"),
                   coco_masks_dir=str(tmp_path / "my_masks"),
                   image_size=(SIZE, SIZE), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    assert (tmp_path / "my_masks" / "img_2_mask.png").is_file()
    assert net.train_loader is not None


def test_coco_conflicts_with_train_dirs(coco_folder, tiny_coco_model):
    """coco_ann_file + train_img_dirs — явная ошибка, а не тихий приоритет."""
    with pytest.raises(ValueError, match="несовместим"):
        lv.train(task="segmentation", model=tiny_coco_model,
                 coco_ann_file=str(coco_folder / "annotations.json"),
                 train_img_dirs=[str(coco_folder / "images")],
                 train_mask_dirs=[str(coco_folder / "coco_masks")],
                 verbose=False)


def test_coco_categories_in_config(coco_folder, tiny_coco_model):
    """COCO-параметры сериализуются в конфиг запуска (воспроизводимость)."""
    net = lv.train(task="segmentation", model=tiny_coco_model, loss="dice_bce",
                   coco_ann_file=str(coco_folder / "annotations.json"),
                   coco_categories=["dot"],
                   image_size=(SIZE, SIZE), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    cfg = TrainConfig.from_net(net)
    params = cfg.to_dict()["params"]
    assert params["coco_ann_file"] == str(coco_folder / "annotations.json")
    assert params["coco_categories"] == ["dot"]
    assert "coco_image_dir" in params and "coco_masks_dir" in params


def test_predict_after_data_removed(coco_folder, tmp_path, tiny_coco_model):
    """Магия весов: predict восстановит запуск даже без COCO-данных на диске."""
    net = lv.train(data=str(coco_folder), model=tiny_coco_model, loss="dice_bce",
                   image_size=(SIZE, SIZE), epochs=1, batch_size=2,
                   device_id=-1, num_workers=0, verbose=False)
    net.fit(save_model_path=str(tmp_path / "models" / "best.pth"),
            save_logs_path=str(tmp_path / "logs.json"))

    # данные перемещены — пути в run_config.json больше не валидны,
    # но predict их не касается (COCO-ключи исключаются при восстановлении)
    moved = tmp_path / "moved_data"
    coco_folder.rename(moved)
    lv.predict(str(tmp_path / "models" / "best.pth"),
               str(moved / "images"),
               output_dir=str(tmp_path / "out"))
    assert (tmp_path / "out" / "masks").is_dir()
