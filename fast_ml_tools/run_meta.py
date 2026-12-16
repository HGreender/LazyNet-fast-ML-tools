"""Метаданные запуска обучения: итог, сохраняемый рядом с весами.

``fit()`` автоматически кладёт ``run_metadata.json`` рядом с весами модели:
timestamp, версии библиотеки/Python/torch, git-коммит, задача/модель/лосс,
устройство, размеры датасетов, best loss, метрики финальной эпохи и
длительность обучения.

Отличие от ``run_config.json``: тот — *входные параметры* запуска
(воспроизводимость), метаданные — *итог* (аудит: что и когда обучалось,
с каким результатом).

Использование::

    from fast_ml_tools.run_meta import save_run_metadata
    save_run_metadata(net, "runs/exp1/run_metadata.json", duration_sec=12.3)
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import datetime

__all__ = ["METADATA_FILENAME", "collect_run_metadata", "save_run_metadata"]

#: Имя файла метаданных рядом с весами
METADATA_FILENAME = "run_metadata.json"


def _git_commit() -> str | None:
    """Короткий git-коммит проекта (best-effort; ``None`` — не git-репозиторий)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001 — метаданные не роняют обучение
        return None


def _torch_version() -> str | None:
    try:
        import torch
        return torch.__version__
    except Exception:  # noqa: BLE001
        return None


def _dataset_sizes(net) -> dict:
    """Размеры train/val датасетов ( SegmentationNet и ClassificationNet)."""
    def _size(dataset):
        try:
            return len(dataset) if dataset is not None else None
        except TypeError:
            return None

    train_ds = getattr(net, "train_dataset", None)
    val_ds = getattr(net, "val_dataset", None)
    if train_ds is None or val_ds is None:
        data = getattr(net, "data", None)
        if data is not None:
            train_ds = train_ds if train_ds is not None else getattr(data, "train_dataset", None)
            val_ds = val_ds if val_ds is not None else getattr(data, "val_dataset", None)
    return {"train": _size(train_ds), "val": _size(val_ds)}


def _logs_summary(net) -> dict:
    """Сводка логов обучения: best loss и метрики финальной эпохи.

    Принимает оба формата: ``EpochsData`` (возвращает ``Engine.fit``) и
    ``EpochsLogger`` (старый API — объект с вложенным ``epoch_logs``).
    """
    logs = getattr(net, "train_logs", None)
    if logs is None:
        return {}
    epoch_logs = getattr(logs, "epoch_logs", None) or logs
    summary: dict = {}
    best_loss = getattr(epoch_logs, "best_loss", None)
    if best_loss is not None and best_loss != float("inf"):
        summary["best_loss"] = float(best_loss)
    metrics = getattr(epoch_logs, "metrics", None)
    if metrics:
        summary["final_metrics"] = metrics[-1]
    epochs_done = getattr(epoch_logs, "epochs", None)
    if epochs_done:
        summary["epochs_completed"] = len(epochs_done)
    return summary


def collect_run_metadata(net,
                         duration_sec: float | None = None,
                         extra: dict | None = None) -> dict:
    """Собирает сводку о запуске обучения из объекта задачи (``FastModel``).

    Args:
        net: объект задачи (``SegmentationNet``/``ClassificationNet``/наследник).
        duration_sec: длительность обучения в секундах (если известна).
        extra: дополнительные поля (перекрывают автоматически собранные).

    Returns:
        Словарь метаданных (``None``-значения отброшены).
    """
    from fast_ml_tools._version import __version__

    image_size = getattr(net, "image_size", None)
    meta: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "library_version": __version__,
        "python_version": platform.python_version(),
        "torch_version": _torch_version(),
        "git_commit": _git_commit(),
        "task": getattr(net, "task", None) or None,
        "model_name": getattr(net, "model_name", None),
        "loss_name": getattr(net, "loss_name", None),
        "device": str(getattr(net, "device", "")) or None,
        "epochs": getattr(net, "epochs", None) or getattr(net, "_epochs", None),
        "batch_size": getattr(net, "batch_size", None),
        "image_size": list(image_size) if image_size else None,
        "dataset": _dataset_sizes(net),
        "duration_sec": round(duration_sec, 1) if duration_sec is not None else None,
    }
    meta.update(_logs_summary(net))
    if extra:
        meta.update(extra)
    return {k: v for k, v in meta.items() if v is not None}


def save_run_metadata(net,
                      path,
                      duration_sec: float | None = None,
                      extra: dict | None = None):
    """Сохраняет метаданные запуска в JSON; возвращает путь к файлу."""
    meta = collect_run_metadata(net, duration_sec=duration_sec, extra=extra)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return path
