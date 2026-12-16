"""Тесты лёгкого ядра: import fast_ml_tools не тянет torch/cv2 (PEP 562)."""
import subprocess
import sys


def test_import_package_without_torch_stack():
    """Подпроцесс: после import fast_ml_tools torch/cv2/albumentations не импортированы."""
    code = (
        "import sys;"
        "import fast_ml_tools;"
        "heavy = [m for m in ('torch', 'cv2', 'albumentations', 'torchvision') "
        "if m in sys.modules];"
        "assert not heavy, heavy"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_heavy_classes_load_lazily():
    """Подпроцесс: до обращения к SegmentationNet torch не импортирован, после — импортирован."""
    code = (
        "import sys;"
        "import fast_ml_tools;"
        "assert 'torch' not in sys.modules;"
        "cls = fast_ml_tools.SegmentationNet;"
        "assert cls is not None;"
        "assert 'torch' in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_available_filters_by_task():
    """available(kind, task=...) фильтрует модели по метаданным задачи."""
    import fast_ml_tools as fml
    clf = fml.available("model", task="classification")
    seg = fml.available("model", task="segmentation")

    assert "resnet18" in clf
    assert "resnet18" not in seg
    assert "efficientnetb4_unet" in seg
    assert "efficientnetb4_unet" not in clf
    # без task — все записи
    assert set(clf) | set(seg) >= set(fml.available("model"))


def test_registry_metadata():
    """Метаданные записей доступны через get_metadata."""
    import fast_ml_tools as fml
    assert fml.MODEL_REGISTRY.get_metadata("resnet18").get("task") == "classification"
    assert fml.LOSS_REGISTRY.get_metadata("dice_bce").get("task") == "segmentation"
    assert fml.MODEL_REGISTRY.get_metadata("no_such") == {}
