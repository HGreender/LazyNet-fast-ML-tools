"""Генерик тренировочного цикла (Engine) — единственный цикл библиотеки.

Epoch loop, early stopping, checkpoint/resume, AMP, seed, логирование, Optuna —
универсальные части, переиспользуемые всеми задачами. Задача описывает только
своё: как обработать батч (:class:`BatchHandler`) и дополнительную статистику
(``extra_stats_fn``).

Генеричность по формату батча — через ``BatchHandler``. Дефолтный
:class:`ImageBatchHandler` работает с парой ``(images, targets)``; для LLM/VAE/
diffusion передаётся свой обработчик (свои поля батча, свой forward/loss) —
ядро цикла при этом не меняется.

Расширение поведения — через ``callbacks`` (``Callback.on_epoch_end`` и др.):
early stopping, сохранение чекпоинта, логирование и Optuna-прuning реализованы
встроенными колбэками и доступны как есть, так и как образец для своих.

Пример (классификация поверх Engine — см. tasks/classification.py)::

    engine = Engine(model, train_loader, val_loader, optimizer, loss_fn,
                    device, extra_stats_fn=lambda o, t: {"acc": ...})
    result = engine.fit(epochs=10, save_path="runs/best.pth")
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    # только для аннотаций (модуль с `from __future__ import annotations`;
    # torch импортируется лениво внутри методов — ядро лёгкое на импорте)
    import torch

from lazyvision.logging import EpochsLogger

__all__ = [
    "Engine",
    "BatchHandler",
    "ImageBatchHandler",
    "Callback",
    "EarlyStoppingCallback",
    "safe_torch_load",
]



def safe_torch_load(path, device, *, weights_only: bool = True):
    """Безопасный ``torch.load``: по умолчанию ``weights_only=True``.

    ``weights_only=False`` выполняет произвольный pickle при загрузке —
    чужой ``.pth`` может содержать вредоносный код. Безопасный режим
    покрывает state_dict'ы, чекпоинты оптимизатора и примитивы; для
    чекпоинтов с нестандартным содержимым (старые scheduler-состояния и т.п.)
    — fallback с явным предупреждением. Загружать в unsafe-режиме следует
    только доверенные файлы.
    """
    import torch

    try:
        return torch.load(path, map_location=device, weights_only=weights_only)
    except Exception as e:  # noqa: BLE001 — любая причина: fallback с предупреждением
        import warnings

        warnings.warn(
            f"Не удалось загрузить '{path}' с weights_only=True ({e}); "
            "повторяю с weights_only=False — загружайте только доверенные файлы.",
            stacklevel=2,
        )
        return torch.load(path, map_location=device, weights_only=False)


class BatchHandler:
    """Стратегия обработки батча: перенос на устройство, forward, лосс.

    Контракт для генеричности Engine по формату данных. Дефолтный
    :class:`ImageBatchHandler` работает с ``(images, targets)``; свои задачи
    (LLM, VAE, diffusion) реализуют этот интерфейс под свой формат батча.

    ``process()`` может вернуть ``(loss, None, None)`` — тогда Engine не
    считает доп. статистику и не обновляет метрики (сценарии, где у батча
    нет пар «выход/цель»: LLM, VAE с реком+KL и т.п.).
    """

    def process(self, model, batch, device, loss_fn):
        """Возвращает ``(loss, outputs, targets)`` для одного батча.

        ``outputs``/``targets`` могут быть ``None`` (нет пар для метрик).
        """
        raise NotImplementedError

    def batch_size(self, batch) -> int:
        """Число объектов в батче (для усреднения лосса по сэмплам)."""
        try:
            return len(batch)
        except TypeError as e:
            raise NotImplementedError from e


class ImageBatchHandler(BatchHandler):
    """Батч = ``(images, targets)`` — стандарт для vision-задач."""

    def process(self, model, batch, device, loss_fn):
        images, targets = batch
        images = images.to(device)
        targets = targets.to(device)
        outputs = model(images)
        loss = loss_fn(outputs, targets)
        return loss, outputs, targets

    def batch_size(self, batch) -> int:
        return int(batch[0].size(0))


class Callback:
    """Хук жизненного цикла обучения. Наследники переопределяют нужные методы."""

    def on_train_start(self, engine: Engine) -> None:
        pass

    def on_epoch_end(self, engine: Engine, logs: dict[str, Any]) -> None:
        """``logs``: epoch, train_loss, val_loss, val_metrics, best_loss, improved."""
        pass

    def on_train_end(self, engine: Engine) -> None:
        pass


class EarlyStoppingCallback(Callback):
    """Останавливает обучение после ``patience`` эпох без улучшения val_loss."""

    def __init__(self, patience: int):
        self.patience = patience
        self.counter = 0

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience

    def on_epoch_end(self, engine: Engine, logs: dict[str, Any]) -> None:
        if logs.get("improved"):
            self.counter = 0
        else:
            self.counter += 1


class Engine:
    """Универсальный цикл обучения: early stopping, checkpoint, AMP, seed.

    Args:
        model: ``nn.Module`` (переносится на ``device``).
        train_loader / val_loader: ``DataLoader`` с батчами ``(images, targets)``;
            ``val_loader=None`` — обучение без валидации (best по train_loss).
        optimizer / loss_fn: оптимизатор и функция потерь.
        device: устройство обучения.
        early_stopping_threshold: эпох без улучшения val_loss до остановки.
        scheduler: планировщик (ReduceLROnPlateau шагает по метрике,
            остальные — по эпохе).
        metrics: список метрик (обновляются через ``make_metric_updater``).
        verbose: tqdm-прогресс и печатные сообщения.
        seed: детерминизм (random/numpy/torch); ``None`` — не задавать.
        amp: automatic mixed precision (активен только на CUDA).
        extra_stats_fn: ``(outputs, targets) -> dict[str, float]`` — доп.
            статистика эпохи (например accuracy); усредняется по батчам.
        gradient_accumulation_steps: батчей на один шаг оптимизатора
            (эмуляция большого батча; must-have для LLM/diffusion).
    """

    def __init__(self,
                 model,
                 train_loader,
                 val_loader,
                 optimizer,
                 loss_fn,
                 device,
                 early_stopping_threshold: int = 10,
                 scheduler=None,
                 metrics: list | None = None,
                 verbose: bool = True,
                 seed: int | None = None,
                 amp: bool = False,
                 extra_stats_fn: Callable[[torch.Tensor, torch.Tensor], dict] | None = None,
                 batch_handler: BatchHandler | None = None,
                 callbacks: list[Callback] | None = None,
                 gradient_accumulation_steps: int = 1,
                 recalibrate_bn: bool = True):
        import torch  # лениво: engine не тянет torch на этапе импорта модуля

        self.model = model.to(device)
        self.train_loader = train_loader
        # val_loader опционален (VAE/LLM-сценарии без валидации): эпоха
        # обходится без validate(), best/early-stopping — по train_loss
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.early_stopping_threshold = early_stopping_threshold
        self.scheduler = scheduler
        self.device = device
        self.verbose = verbose
        self.metrics = metrics or []
        self.extra_stats_fn = extra_stats_fn
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps))

        # Генеричность по формату батча: дефолт — пара (images, targets)
        self.batch_handler = batch_handler or ImageBatchHandler()
        # Пользовательские хуки жизненного цикла (early stopping — встроенный)
        self.callbacks = list(callbacks or [])
        self._early_stopping = EarlyStoppingCallback(early_stopping_threshold)

        # Адаптеры update-логики: специфика формата данных живёт в метриках
        if self.metrics:
            from lazyvision.ml.metrics import make_metric_updater
            for metric in self.metrics:
                metric.to(self.device)
            self._metric_updaters = [(m, make_metric_updater(m)) for m in self.metrics]
        else:
            self._metric_updaters = []

        self.logger = EpochsLogger()
        self.best_loss = float('inf')
        self.current_epoch = 0

        # AMP осмыслен только на CUDA; на CPU флаг безопасно игнорируется
        self.amp = bool(amp) and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        # BN-рекалибровка после обучения: синхронизирует running stats с
        # финальными весами (иначе eval-режим у BN-моделей даёт случайный
        # предикт — EMA stats отстают от меняющихся весов)
        self.recalibrate_bn = recalibrate_bn

        if seed is not None:
            self._set_seed(seed)

    @staticmethod
    def _set_seed(seed: int):
        import random

        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # ------------------------------------------------------------------ батч

    def _process_batch(self, batch, training: bool):
        """ ``(loss, stats)`` одного батча; формат батча — забота BatchHandler.

        Если handler вернул ``(loss, None, None)`` (LLM/VAE/diffusion — нет
        пары «выход/цель»), метрики и доп. статистика пропускаются.
        """
        loss, outputs, targets = self.batch_handler.process(
            self.model, batch, self.device, self.loss_fn)
        has_pairs = outputs is not None and targets is not None
        if not training and has_pairs:
            # метрики обновляются только на валидации (формат — забота адаптера)
            for _metric, update_fn in self._metric_updaters:
                update_fn(outputs, targets)
        stats = (self.extra_stats_fn(outputs, targets)
                 if (self.extra_stats_fn and has_pairs) else {})
        return loss, stats

    def _run_epoch(self, loader, training: bool):
        """Одна эпоха; возвращает (средний лосс, средняя статистика)."""
        import torch
        from tqdm import tqdm

        self.model.train(training)
        # Лосс копится тензором: loss.item() на каждый батч вызывал бы
        # GPU-синхронизацию на каждом шаге; одна синхронизация в конце эпохи
        running_loss = torch.zeros((), dtype=torch.float64)
        n_samples = 0
        stats_sums: dict[str, float] = {}
        stats_n = 0

        accum = self.gradient_accumulation_steps
        total = len(loader) if hasattr(loader, "__len__") else None
        ctx = torch.enable_grad() if training else torch.no_grad()
        iterator = (tqdm(loader, desc="Train" if training else "Valid")
                    if self.verbose else loader)
        with ctx:
            if training:
                self.optimizer.zero_grad()
            for step_idx, batch in enumerate(iterator):
                loss, stats = self._process_batch(batch, training)
                if training:
                    # gradient accumulation: loss масштабируется, шаг оптимизатора
                    # — каждые `accum` батчей (и в конце эпохи на остатке)
                    if self.amp:
                        self.scaler.scale(loss / accum).backward()
                    else:
                        (loss / accum).backward()
                    is_update = ((step_idx + 1) % accum == 0
                                 or (total is not None and step_idx + 1 == total))
                    if is_update:
                        if self.amp:
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            self.optimizer.step()
                        self.optimizer.zero_grad()

                batch_size = self.batch_handler.batch_size(batch)
                running_loss = running_loss + loss.detach() * batch_size
                n_samples += batch_size
                for key, value in stats.items():
                    stats_sums[key] = stats_sums.get(key, 0.0) + value * batch_size
                    stats_n += batch_size
                if self.verbose and training:
                    iterator.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = running_loss.item() / max(n_samples, 1)
        avg_stats = {k: v / max(stats_n, 1) for k, v in stats_sums.items()}
        return avg_loss, avg_stats

    def validate(self):
        """Валидация: (loss, dict метрик и доп. статистики).

        Без ``val_loader`` (VAE/LLM-сценарии) возвращает ``(None, {})`` —
        эпоха в ``fit()`` при этом идёт без валидации.
        """
        if self.val_loader is None:
            return None, {}
        for metric in self.metrics:
            metric.reset()
        avg_loss, avg_stats = self._run_epoch(self.val_loader, training=False)

        result = dict(avg_stats)
        for metric in self.metrics:
            # метрики одного класса различаются по атрибуту metric_name
            name = getattr(metric, "metric_name", None) or metric.__class__.__name__
            try:
                val = metric.compute()
                result[name] = val.item() if hasattr(val, 'numel') and val.numel() == 1 else val
            except Exception as e:  # noqa: BLE001 — метрика не роняет обучение
                # NaN вместо 0.0: ноль мог бы молча быть принят за реальное
                # значение метрики (и исказить логи/решения по её основе)
                logger.warning(f"Ошибка при вычислении метрики {name}: {e} (результат: NaN)")
                result[name] = float("nan")
        return avg_loss, result

    # ------------------------------------------------------------------ чекпоинты

    def save_best_model(self, path):
        """Сохранение весов лучшей модели."""
        import torch

        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def _recalibrate_bn(self):
        """Синхронизация BatchNorm running stats с финальными весами.

        Во время обучения веса меняются, а EMA running stats отстают от них
        (особенно при малом momentum, напр. 0.01 у torchvision-моделей). Из-за
        этого eval-режим (``predict``/валидация) нормализует активации устаревшими
        статистиками и даёт почти случайный вывод, тогда как train-режим (batch
        stats) работает корректно. Прогон train-данных в train-режиме без
        градиентов обновляет stats под текущие веса. Для моделей без BN — no-op.
        """
        import math

        import torch

        if self.train_loader is None:
            return False
        bn_layers = [m for m in self.model.modules()
                     if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        if not bn_layers:
            return False
        moms = [m.momentum for m in bn_layers if m.momentum is not None]
        if moms:
            # EMA-остаток (1-mom)^steps < 0.001 по самому медленному momentum
            steps = math.ceil(math.log(0.001) / math.log(1.0 - min(moms)))
            steps = max(10, min(steps, 1000))
        else:
            steps = 5  # кумулятивный momentum — несколько проходов достаточно
        if self.verbose:
            logger.info(f"BN-рекалибровка: {steps} batch-обновлений")
        was_training = self.model.training
        self.model.train()
        with torch.no_grad():
            done = 0
            while done < steps:
                for batch in self.train_loader:
                    # forward через batch_handler (лосс не нужен, но интерфейс
                    # един — переносит батч на устройство и считает forward)
                    self._process_batch(batch, training=True)
                    done += 1
                    if done >= steps:
                        break
        self.model.train(was_training)
        return True

    def save_checkpoint(self, path, extra_state=None):
        """Сохранение полного состояния тренировки (resume)."""
        import torch

        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.current_epoch,
            'best_loss': self.best_loss,
        }
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        if extra_state:
            checkpoint.update(extra_state)
        torch.save(checkpoint, path)

    def load_checkpoint(self, path) -> bool:
        """Загрузка состояния для продолжения обучения."""
        if not os.path.exists(path):
            return False
        checkpoint = safe_torch_load(path, self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        return True

    def _step_scheduler(self, val_loss):
        """Шаг планировщика: ReduceLROnPlateau — по метрике, остальные — по эпохе.

        Cosine/OneCycle и прочие per-epoch планировщики получают ``step()``
        без аргументов; plateau-режим — по val_loss (или train_loss, если
        валидации нет).
        """
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        if isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    # ------------------------------------------------------------------ цикл

    def fit(self,
            epochs: int,
            save_path,
            log_path=None,
            save_checkpoint_path=None,
            resume_from=None,
            optuna_trial=None) -> dict[str, Any]:
        """Цикл обучения с early stopping; возвращает ``{"best_loss", "train_logs"}``.

        ``train_logs`` — объект ``EpochsData`` (``.val_losses``, ``.metrics``,
        ``.epochs``) — тот же формат, что потребляют ``draw_logs`` и Optuna.

        Args:
            optuna_trial: trial Optuna — репорт промежуточного val_loss и
                прунинг (``TrialPruned``) по эпохам.
            resume_from: чекпоинт для продолжения; если есть ``log_path``,
                счётчик эпох восстанавливается также из логов.
        """
        if resume_from:
            self.load_checkpoint(resume_from)
        start_epoch = self.current_epoch
        # Продолжение из логов: добираем счётчик эпох по последнему записанному
        if resume_from and log_path and os.path.exists(log_path):
            if self.logger.load_logs_json(log_path) and self.logger.epoch_logs.epochs:
                start_epoch = max(start_epoch, self.logger.epoch_logs.epochs[-1] + 1)

        if self.verbose:
            logger.info(f"Start training on {self.device} | "
                        f"Epochs: {start_epoch + 1} -> {epochs}")

        for cb in self.callbacks:
            cb.on_train_start(self)

        for epoch in range(start_epoch, epochs):
            if self._early_stopping.should_stop:
                if self.verbose:
                    logger.info(f"Early stopping triggered at epoch {epoch}. "
                                f"Best Val Loss: {self.best_loss:.4f}")
                break

            self.current_epoch = epoch

            # хук для датасетов со случайными кропами (random-crop тайлинг)
            set_epoch = getattr(getattr(self.train_loader, 'dataset', None), 'set_epoch', None)
            if set_epoch is not None:
                set_epoch(epoch)

            train_loss, _ = self._run_epoch(self.train_loader, training=True)
            # Валидация опциональна: без val_loader best/early-stopping
            # считаются по train_loss (VAE/LLM-сценарии)
            val_loss, val_metrics = self.validate()
            if val_loss is None:
                val_loss = train_loss

            if self.scheduler:
                self._step_scheduler(val_loss)

            improved = val_loss < self.best_loss
            if improved:
                self.best_loss = val_loss
                self.save_best_model(save_path)
                if save_checkpoint_path:
                    self.save_checkpoint(save_checkpoint_path)

            if self.verbose:
                extra = " | ".join(f"{k}: {v:.4f}" for k, v in val_metrics.items())
                line = f"Epoch {epoch + 1}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}"
                logger.info(f"{line} | {extra}" if extra else line)

            if log_path:
                self.logger.add_and_save_logs_json(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    best_loss=self.best_loss,
                    metrics=val_metrics,
                    path=log_path,
                )

            logs = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "best_loss": self.best_loss,
                "improved": improved,
            }
            self._early_stopping.on_epoch_end(self, logs)
            for cb in self.callbacks:
                cb.on_epoch_end(self, logs)

            # Optuna: промежуточный репорт и прунинг (импорт ленивый — ядро лёгкое)
            if optuna_trial is not None:
                optuna_trial.report(val_loss, epoch)
                if optuna_trial.should_prune():
                    import optuna as _optuna
                    raise _optuna.exceptions.TrialPruned()

        for cb in self.callbacks:
            cb.on_train_end(self)

        # BN-рекалибровка: синхронизирует running stats с финальными весами.
        # Без неё eval-режим (predict/валидация) у BN-моделей даёт случайный
        # вывод. Пересохраняем модель только если BN реально рекалиброван и
        # обучение шло: «best», сохранённый в ходе обучения, мог быть ранней
        # эпохой со старыми BN-статами (val_loss у BN-моделей до рекалибровки
        # недостоверен и не «улучшается»). Для моделей без BN пересейв не
        # делается — сохраняется корректная семантика выбора лучшей эпохи.
        if self.recalibrate_bn and self.best_loss < float("inf"):
            if self._recalibrate_bn() and save_path:
                self.save_best_model(save_path)

        if self.verbose:
            logger.info(f"Training finished. Best Val Loss: {self.best_loss:.4f}")
        return {"best_loss": self.best_loss, "train_logs": self.logger.epoch_logs}
