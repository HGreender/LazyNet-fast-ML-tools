"""Задача классификации изображений по папкам с классами.

Доказательство расширяемости архитектуры: новая задача добавляется своим
TaskSpec + builder'ом + компактной спецификацией поверх генерик-движка
(``fast_ml_tools.engine.Engine``), без изменения ядра.

Формат данных — ImageFolder-подобный: root/<class_name>/*.jpg.
Модели — из torchvision (подтягивается транзитивно через smp).

Модуль лёгкий: torch/cv2 импортируются внутри методов, поэтому
``import fast_ml_tools`` не тянет тяжёлый стек на этапе импорта.
"""
from __future__ import annotations

import os
from typing import Any

from fast_ml_tools.paths import PathArg, resolve_path
from fast_ml_tools.protocol import FastModel
from fast_ml_tools.registry import (LOSS_REGISTRY,
                                    MODEL_REGISTRY,
                                    TASK_REGISTRY,
                                    ModelContext)
from fast_ml_tools.tasks.base import TaskSpec
from fast_ml_tools.data_module import ClassificationDataModule

VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


# ---------------------------------------------------------------------------
# Модели (fabrics) — регистрируются в MODEL_REGISTRY при импорте модуля
# ---------------------------------------------------------------------------

def _torchvision_model(name: str):
    """Фабрика torchvision-модели под общий контракт factory(classes, activation)."""
    def factory(classes, activation=None):
        import torchvision.models as tvm
        n_classes = len(classes) if isinstance(classes, (list, tuple)) else int(classes)
        base = getattr(tvm, name)
        return base(num_classes=n_classes)
    return factory


for _name in ("resnet18", "resnet50", "efficientnet_b0", "mobilenet_v3_small"):
    MODEL_REGISTRY.register(_name, task="classification")(_torchvision_model(_name))

# Лосс классификации — через реестр (единственная точка правды): раньше
# ClassificationNet хардкодил torch.nn.CrossEntropyLoss(), игнорируя
# default_loss задачи. Теперь loss_name резолвится здесь же.
LOSS_REGISTRY.add("cross_entropy", "torch.nn:CrossEntropyLoss",
                  task="classification")


# ---------------------------------------------------------------------------
# Датасет
# ---------------------------------------------------------------------------

class ClassDirsDataset:
    """Датасет классификации в формате ImageFolder: root/<class_name>/*.jpg.

    Не наследуется от ``torch.utils.data.Dataset`` (маркерный базовый класс
    не нужен: ``DataLoader`` принимает любой объект с ``__len__``/``__getitem__``),
    чтобы модуль не импортировал torch на этапе импорта.
    """

    def __init__(self, root_dir: PathArg, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.classes = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )
        if not self.classes:
            raise ValueError(f"В {root_dir} не найдено подпапок с классами")

        self.samples: list[tuple[str, int]] = []
        for cls_idx, cls_name in enumerate(self.classes):
            cls_dir = os.path.join(root_dir, cls_name)
            for f in sorted(os.listdir(cls_dir)):
                if f.lower().endswith(VALID_EXTENSIONS):
                    self.samples.append((os.path.join(cls_dir, f), cls_idx))

        if not self.samples:
            raise ValueError(f"В {root_dir} не найдено изображений")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import cv2
        path, label = self.samples[idx]
        img_cv = cv2.imread(path)
        if img_cv is None:
            raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
        img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            # albumentations Compose: передаём image= и достаём результат по ключу
            img_rgb = self.transform(image=img_rgb)['image']
        return img_rgb, label


def get_classification_augmentation(phase: str = 'train', size: tuple = (224, 224)):
    """Аугментации классификации (ImageNet-нормализация); phase='valid' — без ауг."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    transforms = [A.Resize(size[0], size[1])]
    if phase == 'train':
        transforms += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.1)]
    transforms += [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]
    return A.Compose(transforms)

# ---------------------------------------------------------------------------
# Трейнер: компактная спецификация поверх генерик-движка Engine
# ---------------------------------------------------------------------------

class ClassificationTrainer:
    """Обучение/валидация классификации поверх ``Engine`` (композиция).

    Цикл, early stopping, чекпоинты и логирование — забота ``Engine``;
    здесь описано только специфичное: accuracy как доп. статистика батча.
    Engine импортируется лениво, чтобы модуль оставался лёгким на импорте.

    Публичный API сохранён: конструктор и ``fit(epochs, save_path)``
    (возвращает best_loss) — как у самостоятельного трейнера до рефакторинга.
    """

    def __init__(self, model, train_loader, val_loader, optimizer, loss_fn,
                 device, early_stopping_threshold: int = 10, verbose: bool = True,
                 seed: int | None = None, amp: bool = False):
        from fast_ml_tools.engine import Engine

        def extra_stats(outputs, targets):
            return {"acc": (outputs.argmax(1) == targets).float().mean().item()}

        self._engine = Engine(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            early_stopping_threshold=early_stopping_threshold,
            verbose=verbose,
            seed=seed,
            amp=amp,
            extra_stats_fn=extra_stats,
        )

    def fit(self, epochs: int, save_path: str = './lazy_data/models/best_classifier.pth'):
        """Обучение; возвращает best_loss (совместимость со старым API)."""
        result = self._engine.fit(epochs=epochs, save_path=save_path)
        return result["best_loss"]


# ---------------------------------------------------------------------------
# Обёртка с API fit/predict (аналог LazyNet для классификации)
# ---------------------------------------------------------------------------

class ClassificationNet(FastModel):
    """Быстрая классификация: кинул папку с классами — получил модель и инференс.

    Единый контракт всех задач (``FastModel``): ``config``/``save_config()``
    сериализуют запуск, ``predict()`` — алиас ``predict_folder()``.
    """

    task = "classification"

    def __init__(self,
                 model_name: str = None,
                 model=None,
                 model_path: PathArg = None,
                 loss_name: str = None,
                 classes: list = None,
                 train_dir: PathArg = None,
                 val_dir: PathArg = None,
                 image_size: tuple = (224, 224),
                 epochs: int = 10,
                 batch_size: int = 32,
                 lr: float = 1e-3,
                 weight_decay: float = 1e-4,
                 early_stopping_threshold: int = 5,
                 device_id: int = 0,
                 num_workers: int = 0,
                 verbose: bool = True,
                 base_dir: PathArg = None,
                 seed: int | None = None,
                 amp: bool = False):
        import torch  # лениво: модуль лёгкий на импорте
        from fast_ml_tools.ml.utils import get_device

        super().__init__(base_dir)
        self.device = get_device(device_id)
        self.verbose = verbose
        self.image_size = image_size
        self.model_path = resolve_path(model_path, self.base_dir)

        # Параметры для сериализуемого конфига (config/save_config/from_config)
        self.model_name = model_name
        self.loss_name = loss_name or "cross_entropy"
        self.train_dir = resolve_path(train_dir, self.base_dir)
        self.val_dir = resolve_path(val_dir, self.base_dir)
        self._epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping_threshold = early_stopping_threshold
        self.device_id = device_id
        self.num_workers = num_workers
        self.seed = seed

        self.model = None
        self.trainer = None
        # Данные делегированы ClassificationDataModule; classes могут приходить
        # также из конфига запуска (магический predict без training-данных)
        self.data = None
        self._classes_override = None

        # Сначала определяем число классов по данным (если заданы), затем
        # создаём модель с правильной финальной головой — иначе при N!=2
        # логиты не совпадут с метками и CrossEntropyLoss упадёт.
        if train_dir:
            self.data = ClassificationDataModule(
                train_dir=self.train_dir, val_dir=self.val_dir,
                image_size=image_size, batch_size=batch_size, num_workers=num_workers,
            )
        elif classes is not None:
            # Восстановление без исходных данных (магический predict):
            # число классов берётся из конфига запуска
            self._classes_override = list(classes)

        if model is not None:
            self.model = model
        elif model_name is not None:
            n_classes = len(self.classes) if self.classes else 2
            # Реестр — единственная точка правды; create() адаптируется
            # к контракту фабрики (ctx — новый стиль, classes — legacy)
            ctx = ModelContext(n_classes=n_classes)
            self.model = MODEL_REGISTRY.create(model_name, ctx=ctx, classes=n_classes)
        else:
            raise ValueError("Укажите model_name или готовый объект model")

        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=False))
            print(f'Веса загружены из {model_path}')

        if self.model is not None and self.train_loader:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                               weight_decay=weight_decay)
            # Лосс — через реестр (loss_name или дефолт задачи cross_entropy)
            self.loss_fn = LOSS_REGISTRY.create(self.loss_name)
            self.trainer = ClassificationTrainer(
                model=self.model, train_loader=self.train_loader, val_loader=self.val_loader,
                optimizer=self.optimizer, loss_fn=self.loss_fn, device=self.device,
                early_stopping_threshold=early_stopping_threshold, verbose=verbose,
                seed=seed, amp=amp)
    # -- доступ к данным: делегировано ClassificationDataModule (self.data) --
    # атрибуты сохранены для обратной совместимости (тесты, внешний код)

    @property
    def classes(self):
        """Список имён классов: из данных (если обучали) или из конфига (магический predict)."""
        if self.data is not None and self.data.classes is not None:
            return self.data.classes
        return self._classes_override

    @property
    def train_loader(self):
        return self.data.train_loader if self.data is not None else None

    @property
    def val_loader(self):
        return self.data.val_loader if self.data is not None else None

    @property
    def train_dataset(self):
        return self.data.train_dataset if self.data is not None else None

    @property
    def val_dataset(self):
        return self.data.val_dataset if self.data is not None else None

    def _config_params(self) -> dict[str, Any]:
        """Сериализуемые параметры запуска (единый контракт FastModel)."""
        return {
            "model_name": self.model_name,
            "loss_name": self.loss_name,
            "classes": list(self.classes) if self.classes else None,
            "train_dir": str(self.train_dir) if self.train_dir else None,
            "val_dir": str(self.val_dir) if self.val_dir else None,
            "image_size": tuple(self.image_size),
            "epochs": self._epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "early_stopping_threshold": self.early_stopping_threshold,
            "device_id": self.device_id,
            "num_workers": self.num_workers,
            "seed": self.seed,
        }

    def fit(self,
            save_model_path: PathArg = './lazy_data/models/best_classifier.pth',
            auto_save_config: bool = True,
            auto_save_metadata: bool = True):
        if self.trainer is None:
            raise RuntimeError("Невозможно запустить fit(): нет train_dir/модели/лоадера")
        import time
        save_model_path = resolve_path(save_model_path, self.base_dir)
        _t0 = time.monotonic()
        best_loss = self.trainer.fit(epochs=self._epochs, save_path=save_model_path)
        duration_sec = time.monotonic() - _t0
        self.model_path = save_model_path

        # Автосохранение конфига запуска рядом с весами (воспроизводимость)
        if auto_save_config:
            try:
                config_path = os.path.join(os.path.dirname(save_model_path) or '.',
                                           'run_config.json')
                # save_model_path уже нормализован относительно base_dir —
                # пишем напрямую, без повторного resolve (иначе двойная вложенность)
                self.config.save(config_path)
            except Exception as e:  # noqa: BLE001 — конфиг не роняет обучение
                if self.verbose:
                    print(f"Не удалось сохранить конфиг запуска: {e}")

        # Автосохранение метаданных обучения рядом с весами (аудит запуска)
        if auto_save_metadata:
            try:
                from fast_ml_tools.run_meta import (METADATA_FILENAME,
                                                    save_run_metadata)
                meta_path = os.path.join(os.path.dirname(save_model_path) or '.',
                                         METADATA_FILENAME)
                # у классификации нет train_logs — best loss передаём явно
                save_run_metadata(self, meta_path, duration_sec=duration_sec,
                                  extra={"best_loss": float(best_loss)})
            except Exception as e:  # noqa: BLE001 — метаданные не роняют обучение
                if self.verbose:
                    print(f"Не удалось сохранить метаданные обучения: {e}")
    def predict_image(self, image_rgb, top_k: int = 1):
        """[(class_name, prob), ...] для одного RGB-изображения."""
        import numpy as np
        import torch

        self.model.eval()
        tf = get_classification_augmentation('valid', self.image_size)
        tensor = tf(image=image_rgb)['image'].unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [(self.classes[i] if self.classes else str(i), float(probs[i])) for i in top_idx]

    def predict(self, input_dir: PathArg,
                output_dir: PathArg = './lazy_data/class_predictions/'):
        """Единый контракт FastModel: алиас ``predict_folder``."""
        return self.predict_folder(input_dir, output_dir=output_dir)

    def predict_folder(self, input_dir: PathArg,
                       output_dir: PathArg = './lazy_data/class_predictions/'):
        """Пакетный предикт папки; сохраняет CSV с классами и вероятностями."""
        import csv

        import cv2
        from tqdm import tqdm

        input_dir = resolve_path(input_dir, self.base_dir)
        output_dir = resolve_path(output_dir, self.base_dir)
        os.makedirs(output_dir, exist_ok=True)
        files = sorted(
            os.path.join(input_dir, f) for f in os.listdir(input_dir)
            if f.lower().endswith(VALID_EXTENSIONS)
        )
        rows = []
        for path in tqdm(files, desc="Classify"):
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            cls, prob = self.predict_image(img)[0]
            rows.append({"file": os.path.basename(path), "class": cls, "prob": prob})
        out_csv = os.path.join(output_dir, "predictions.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "class", "prob"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Готово! Результаты в {out_csv}")
        return out_csv


def build_classification(model: str | None = None, loss: str | None = None, **kwargs: Any):
    """Builder задачи классификации для фасада fml.train(task='classification', ...).

    ``loss`` теперь честно доходит до модели: раньше он игнорировался, а
    ClassificationNet хардкодил CrossEntropyLoss.
    """
    return ClassificationNet(model_name=model, loss_name=loss, **kwargs)


CLASSIFICATION_TASK = TaskSpec(
    name="classification",
    description="Классификация изображений по папкам с классами (ImageFolder-формат)",
    default_model="resnet18",
    default_loss="cross_entropy",
    builder=build_classification,
    tags=["vision"],
)

TASK_REGISTRY.register("classification")(CLASSIFICATION_TASK)
