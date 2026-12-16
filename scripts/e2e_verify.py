"""Финальная end-to-end проверка рефакторинга: сегментация + классификация + конфиг + плагины."""
import os
import tempfile

import cv2
import numpy as np

import fast_ml_tools as fml

print("=" * 60)
print("1. РЕЕСТРЫ И ФАСАД")
print("=" * 60)
print("  задачи:      ", fml.available("task"))
print("  модели:      ", fml.available("model"))
print("  лоссы:       ", fml.available("loss"))
print("  аугментации: ", fml.available("augmentation"))
print("  discover_plugins():", fml.discover_plugins())

print()
print("=" * 60)
print("2. КЛАССИФИКАЦИЯ «ПОД КЛЮЧ» (кинул папки -> получил результат)")
print("=" * 60)
tmp = tempfile.mkdtemp()
data_dir = os.path.join(tmp, "data")
rng = np.random.default_rng(42)
for cls in ("cats", "dogs"):
    cls_dir = os.path.join(data_dir, cls)
    os.makedirs(cls_dir)
    for i in range(3):
        img = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
        cv2.imwrite(os.path.join(cls_dir, f"{cls}_{i}.png"),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

clf = fml.train(task="classification", model="mobilenet_v3_small",
                train_dir=data_dir, image_size=(48, 48), epochs=1,
                batch_size=2, device_id=-1, num_workers=0, verbose=False)
clf.fit(save_model_path=os.path.join(tmp, "clf.pth"))
print("  тип:", type(clf).__name__, "| классы:", clf.classes)

# предикт одного изображения
test_img = rng.integers(0, 255, (48, 48, 3), dtype=np.uint8)
print("  predict_image:", clf.predict_image(test_img, top_k=2))

# пакетный предикт папки
csv_path = clf.predict_folder(data_dir, output_dir=os.path.join(tmp, "clf_pred"))
print("  predict_folder -> ", os.path.basename(csv_path), "существует:", os.path.exists(csv_path))

print()
print("=" * 60)
print("3. КОНФИГ-ВОСПРОИЗВОДИМОСТЬ (сегментация)")
print("=" * 60)
seg = fml.train(task="segmentation", model="efficientnetb4_unet_1ch",
                loss="dice_bce", image_size=(64, 64))
cfg_path = os.path.join(tmp, "run_config.json")
seg.save_config(cfg_path)
print("  конфиг сохранён:", os.path.exists(cfg_path))

# восстановление из конфига
restored = fml.from_config(cfg_path)
print("  восстановлен тип:", type(restored).__name__,
      "| model_name:", restored.model_name, "| loss_name:", restored.loss_name)

print()
print("=" * 60)
print("4. РАСШИРЕНИЕ РЕЕСТРОМ (без правки ядра)")
print("=" * 60)
import torch.nn as nn  # noqa: E402 — e2e-скрипт: импорт после секции регистрации


@fml.register_model("e2e_tiny_unet")
def e2e_tiny_unet(classes, activation=None):
    n = len(classes) if isinstance(classes, (list, tuple)) else classes
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, n, 1))


print("  кастомная модель в реестре:", "e2e_tiny_unet" in fml.MODEL_REGISTRY)
net = fml.train(task="segmentation", model="e2e_tiny_unet", loss="focal", image_size=(64, 64))
mask = net.predict_image((np.random.rand(80, 80, 3) * 255).astype("uint8"))
print("  predict_image ->", mask.shape, mask.dtype, "values:", np.unique(mask))

print()
print("E2E VERIFICATION OK")
