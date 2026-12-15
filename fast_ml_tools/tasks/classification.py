"""Задача классификации изображений по папкам с классами.

Доказательство расширяемости архитектуры: новая задача добавляется своим
TaskSpec + builder'ом + компактным трейнером, без изменения ядра (LazyNet).

Формат данных — ImageFolder-подобный: root/<class_name>/*.jpg.
Модели — из torchvision (подтягивается транзитивно через smp).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from fast_ml_tools.paths import PathArg, resolve_path
from fast_ml_tools.registry import MODEL_REGISTRY, TASK_REGISTRY
from fast_ml_tools.tasks.base import TaskSpec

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
    MODEL_REGISTRY.register(_name)(_torchvision_model(_name))


# ---------------------------------------------------------------------------
# Датасет
# ---------------------------------------------------------------------------

class ClassDirsDataset(Dataset):
    """Датасет классификации в формате ImageFolder: root/<class_name>/*.jpg."""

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
# Трейнер (компактный, отдельно от сегментационного Trainer)
# ---------------------------------------------------------------------------

class ClassificationTrainer:
    """Минимальный цикл обучения/валидации классификации с early stopping."""

    def __init__(self, model, train_loader, val_loader, optimizer, loss_fn,
                 device, early_stopping_threshold: int = 10, verbose: bool = True):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.early_stopping_threshold = early_stopping_threshold
        self.verbose = verbose
        self.best_loss = float('inf')

    def _run_epoch(self, loader, train: bool):
        self.model.train(train)
        running_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            iterator = tqdm(loader, desc="Train" if train else "Valid") if self.verbose else loader
            for images, labels in iterator:
                images = images.to(self.device)
                labels = labels.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.loss_fn(outputs, labels)
                if train:
                    loss.backward()
                    self.optimizer.step()
                running_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
                total += images.size(0)
        return running_loss / max(total, 1), correct / max(total, 1)

    def fit(self, epochs: int, save_path: str = './lazy_data/models/best_classifier.pth'):
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        counter = 0
        for epoch in range(epochs):
            if counter >= self.early_stopping_threshold:
                break
            train_loss, train_acc = self._run_epoch(self.train_loader, train=True)
            val_loss, val_acc = self._run_epoch(self.val_loader, train=False)
            print(f"Epoch {epoch + 1}/{epochs} | Train: {train_loss:.4f}/{train_acc:.3f} "
                  f"| Val: {val_loss:.4f}/{val_acc:.3f}")
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
                counter = 0
            else:
                counter += 1
        return self.best_loss


# ---------------------------------------------------------------------------
# Обёртка с API fit/predict (аналог LazyNet для классификации)
# ---------------------------------------------------------------------------

class ClassificationNet:
    """Быстрая классификация: кинул папку с классами — получил модель и инференс."""

    def __init__(self,
                 model_name: str = None,
                 model=None,
                 model_path: PathArg = None,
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
                 base_dir: PathArg = None):
        from fast_ml_tools.ml.utils import get_device
        self.device = get_device(device_id)
        self.verbose = verbose
        self.image_size = image_size
        # Пути нормализуются: str | Path → Path относительно base_dir
        self.base_dir = Path(os.fspath(base_dir)) if base_dir is not None else None
        self.model_path = resolve_path(model_path, self.base_dir)
        self._epochs = epochs

        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.trainer = None
        self.classes = None

        # Сначала определяем число классов по данным (если заданы), затем
        # создаём модель с правильной финальной головой — иначе при N!=2
        # логиты не совпадут с метками и CrossEntropyLoss упадёт.
        if train_dir:
            self._build_loaders(resolve_path(train_dir, self.base_dir),
                                resolve_path(val_dir, self.base_dir),
                                batch_size, num_workers)

        if model is not None:
            self.model = model
        elif model_name is not None:
            n_classes = len(self.classes) if self.classes else 2
            self.model = MODEL_REGISTRY.get(model_name)(classes=n_classes)
        else:
            raise ValueError("Укажите model_name или готовый объект model")

        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(
                torch.load(model_path, map_location=self.device, weights_only=False))
            print(f'Веса загружены из {model_path}')

        if self.model is not None and self.train_loader:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr,
                                               weight_decay=weight_decay)
            self.loss_fn = nn.CrossEntropyLoss()
            self.trainer = ClassificationTrainer(
                model=self.model, train_loader=self.train_loader, val_loader=self.val_loader,
                optimizer=self.optimizer, loss_fn=self.loss_fn, device=self.device,
                early_stopping_threshold=early_stopping_threshold, verbose=verbose)

    def _build_loaders(self, train_dir, val_dir, batch_size, num_workers):
        train_tf = get_classification_augmentation('train', self.image_size)
        val_tf = get_classification_augmentation('valid', self.image_size)
        train_ds = ClassDirsDataset(train_dir, transform=train_tf)
        self.classes = train_ds.classes
        self.val_loader = None
        if val_dir and os.path.isdir(val_dir):
            val_ds = ClassDirsDataset(val_dir, transform=val_tf)
            self.val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=True)
        else:
            # без отдельной валидации — валидируемся на train (упрощённый режим)
            self.val_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                                         num_workers=num_workers, pin_memory=True)
        self.train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                       num_workers=num_workers, pin_memory=True)

    def fit(self, save_model_path: PathArg = './lazy_data/models/best_classifier.pth'):
        if self.trainer is None:
            raise RuntimeError("Невозможно запустить fit(): нет train_dir/модели/лоадера")
        save_model_path = resolve_path(save_model_path, self.base_dir)
        self.trainer.fit(epochs=self._epochs, save_path=save_model_path)
        self.model_path = save_model_path

    def predict_image(self, image_rgb: np.ndarray, top_k: int = 1):
        """[(class_name, prob), ...] для одного RGB-изображения."""
        self.model.eval()
        tf = get_classification_augmentation('valid', self.image_size)
        tensor = tf(image=image_rgb)['image'].unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze(0).cpu().numpy()
        top_idx = np.argsort(probs)[::-1][:top_k]
        return [(self.classes[i] if self.classes else str(i), float(probs[i])) for i in top_idx]

    def predict_folder(self, input_dir: PathArg, output_dir: PathArg = './lazy_data/class_predictions/'):
        """Пакетный предикт папки; сохраняет CSV с классами и вероятностями."""
        import csv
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
    """Builder задачи классификации для фасада fml.train(task='classification', ...)."""
    return ClassificationNet(model_name=model, **kwargs)


CLASSIFICATION_TASK = TaskSpec(
    name="classification",
    description="Классификация изображений по папкам с классами (ImageFolder-формат)",
    default_model="resnet18",
    default_loss="cross_entropy",
    builder=build_classification,
    tags=["vision"],
)

TASK_REGISTRY.register("classification")(CLASSIFICATION_TASK)