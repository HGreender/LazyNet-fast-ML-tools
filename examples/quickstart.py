"""
Быстрый старт: обучение модели бинарной сегментации и инференс.

Показывает основной цикл работы с ``LazyNet``:

    инициализация -> обучение (fit) -> предсказания -> графики обучения

Заполните ``BASE_DIR`` путями к своим данным и запустите:

    python examples/quickstart.py

``LazyNet`` принимает *списки* папок с изображениями и масками
(по одной папке на каждый набор), поэтому пути передаются списками.
"""

from fast_ml_tools import LazyNet

# ---------------------------------------------------------------------------
# 1. Настройки данных
# ---------------------------------------------------------------------------
BASE_DIR = r"path_to_directory/"  # <- укажите путь к своим данным

# Доступные модели (MODEL_FACTORIES):
#   efficientnetb4_unet, efficientnetb4_unet_1ch,
#   efficientnetb4_unet++, efficientnetb4_unet++_1ch
# Доступные функции потерь (LOSS_FACTORIES):
#   focal, dice_bce, dice_focal, iou_focal, lovasz_bce
# (словари MODEL_FACTORIES / LOSS_FACTORIES — в модуле fast_ml_tools.lazy.lazy)

model = LazyNet(
    model_name="efficientnetb4_unet",
    loss_name="dice_focal",
    train_img_dirs=[BASE_DIR + "images/"],
    train_mask_dirs=[BASE_DIR + "masks/"],
    mask_suffix="_mask",          # суффикс масок в именах файлов
    image_size=(512, 512),
    train_ratio=0.85,             # доля обучающей выборки (если нет val_*)
    train_val_seed=42,
    epochs=10,
    batch_size=8,
    lr=1e-4,
    classes=["target"],
    device_id=0,
    verbose=True,
)

# ---------------------------------------------------------------------------
# 2. Обучение
# ---------------------------------------------------------------------------
model.fit(
    save_model_path="./runs/best_model.pth",
    save_logs_path="./runs/logs.json",
    save_checkpoint_path="./runs/checkpoint.pth",  # для продолжения обучения
)

# ---------------------------------------------------------------------------
# 3. Инференс
# ---------------------------------------------------------------------------
# 3a. Одно изображение
model.predict_single(
    image_path="./data/image.png",
    threshold=0.5,
    visualize=False,
    save_mask_path="./out/mask.png",
    save_overlay_path="./out/overlay.png",   # маска поверх изображения
)

# 3b. Папка изображений (пакетный режим)
model.predict_folder(
    input_dir="./data/images/",
    output_dir="./out/predictions/",
    threshold=0.5,
    save_masks=True,
    save_concat=True,
    save_overlay=True,
)

# ---------------------------------------------------------------------------
# 4. Графики обучения
# ---------------------------------------------------------------------------
model.draw_logs("./runs/logs.json")