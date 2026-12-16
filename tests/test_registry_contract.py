"""Тесты реестра: явный контракт фабрик и повторная регистрация (overwrite).

Закрывает риск сигнатурной эвристики ``_call_factory``: фабрика с параметром
по имени ``classes``, не являющаяся legacy, классифицируется неверно, если
не задать контракт явно (метаданные ``contract="ctx"`` / ``"legacy"``).
"""
import pytest

from fast_ml_tools.registry import ModelContext, Registry


def test_explicit_contract_ctx_overrides_signature_heuristic():
    """Фабрика с параметром 'classes', но contract='ctx' — вызывается с ctx."""
    reg = Registry("model")
    calls = []

    def factory(classes=None):
        calls.append(classes)
        return "model"

    reg.add("m", factory, contract="ctx")
    ctx = ModelContext(n_classes=7)
    assert reg.create("m", ctx=ctx) == "model"
    assert calls == [ctx]


def test_explicit_contract_ctx_for_factory_with_other_param_name():
    """contract='ctx' работает, даже если параметр фабрики называется иначе."""
    reg = Registry("model")

    def factory(context):
        return context.n_classes

    reg.add("m", factory, contract="ctx")
    assert reg.create("m", ctx=ModelContext(n_classes=3)) == 3


def test_signature_heuristic_fallback_unchanged():
    """Без явного контракта legacy-эвристика сигнатуры работает как раньше."""
    reg = Registry("model")

    def legacy_factory(classes, activation=None):
        return (classes, activation)

    reg.add("m", legacy_factory)
    ctx = ModelContext(n_classes=2, activation="sigmoid")
    assert reg.create("m", ctx=ctx) == (2, "sigmoid")


def test_overwrite_replaces_entry():
    """overwrite=True заменяет запись; без него повтор по-прежнему запрещён."""
    reg = Registry("model")
    reg.add("m", lambda: "first")
    assert reg.create("m") == "first"

    reg.add("m", lambda: "second", overwrite=True)
    assert reg.create("m") == "second"

    with pytest.raises(ValueError):
        reg.add("m", lambda: "third")


def test_overwrite_string_factory_reresolves():
    """После overwrite строковой фабрики кэш резолва сбрасывается."""
    from fast_ml_tools import paths
    from fast_ml_tools.registry import ModelContext as MC

    reg = Registry("model")
    reg.add("m", "fast_ml_tools.registry:ModelContext")
    assert reg.get("m") is MC  # строка зарезолвлена и закэширована

    reg.add("m", "fast_ml_tools.paths:resolve_path", overwrite=True)
    assert reg.get("m") is paths.resolve_path  # кэш сброшен, резолвится заново


def test_contract_visible_in_info():
    """Контракт и метаданные видны в справке info()."""
    reg = Registry("model")
    reg.add("m", lambda ctx: ctx, contract="ctx", task="segmentation")
    info = reg.info("m")
    assert info["contract"] == "ctx"
    assert info["task"] == "segmentation"
