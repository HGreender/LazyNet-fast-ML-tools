"""Тесты лёгкого ядра: import lazyvision не тянет torch/cv2 (PEP 562)."""
import subprocess
import sys


def test_import_package_without_torch_stack():
    """Подпроцесс: после import lazyvision torch/cv2/albumentations не импортированы."""
    code = (
        "import sys;"
        "import lazyvision;"
        "heavy = [m for m in ('torch', 'cv2', 'albumentations', 'torchvision') "
        "if m in sys.modules];"
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_heavy_classes_load_lazily():
    """Подпроцесс: до обращения к SegmentationNet torch не импортирован, после — импортирован."""
    code = (
        "import sys;"
        "import lazyvision;"
        "assert 'torch' not in sys.modules;"
        "cls = lazyvision.SegmentationNet;"
        "assert cls is not None;"
        "assert 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_available_filters_by_task():
    """available(kind, task=...) фильтрует модели по метаданным задачи."""
    import lazyvision as lv
    clf = lv.available("model", task="classification")
    seg = lv.available("model", task="segmentation")

    assert "resnet18" in clf
    assert "resnet18" not in seg
    assert "efficientnetb4_unet" in seg
    assert "efficientnetb4_unet" not in clf
    # без task — все записи
    assert set(clf) | set(seg) >= set(lv.available("model"))


def test_registry_metadata():
    """Метаданные записей доступны через get_metadata."""
    import lazyvision as lv
    assert lv.MODEL_REGISTRY.get_metadata("resnet18").get("task") == "classification"
    assert lv.LOSS_REGISTRY.get_metadata("dice_bce").get("task") == "segmentation"
    assert lv.MODEL_REGISTRY.get_metadata("no_such") == {}
