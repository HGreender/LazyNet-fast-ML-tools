"""Тесты обнаружения плагинов через entry points."""
from fast_ml_tools.plugins import ENTRY_POINT_GROUP, discover_plugins


def test_discover_plugins_returns_list():
    """discover_plugins не падает и возвращает список (возможно, пустой)."""
    result = discover_plugins()
    assert isinstance(result, list)
    assert all(isinstance(name, str) for name in result)


def test_entry_point_group_name():
    assert ENTRY_POINT_GROUP == "fast_ml_tools"


def test_registered_models_still_available_after_plugin_scan():
    """Обнаружение плагинов не должно ломать уже зарегистрированные модели."""
    import fast_ml_tools as fml
    # встроенные модели сегментации должны остаться доступными
    for name in ("efficientnetb4_unet", "efficientnetb4_unet++"):
        assert name in fml.MODEL_REGISTRY
