"""
Поиск гиперпараметров через ``LazyNetOptuna`` (на базе Optuna).

``LazyNetOptuna`` перебирает модели, функции потерь и гиперпараметры
(lr, weight_decay, batch_size, lr_factor и др.), обучая ``LazyNet``
для каждой комбинации и минимизируя val_loss.

Результаты сохраняются в SQLite (``save_dir/study.db``), поэтому
повторный запуск *продолжает* существующее исследование, а не начинает
заново.

    python examples/optuna_tuning.py
"""

from fast_ml_tools import LazyNetOptuna

BASE_DIR = r"path_to_directory/"  # <- укажите путь к своим данным

optimizer = LazyNetOptuna(
    train_img_dirs=[BASE_DIR + "images/"],
    train_mask_dirs=[BASE_DIR + "masks/"],
    mask_suffix="_mask",
    image_size=(512, 512),
    classes=["target"],
    epochs=15,                 # эпох на один trial
    n_trials=20,               # число trials
    save_dir="./optuna_runs",  # сюда пишется study.db и чекпоинты trials
    # --- Пространства поиска (можно сузить под задачу) ---
    models_names_space=["efficientnetb4_unet", "efficientnetb4_unet++"],
    losses_space=["dice_focal", "iou_focal", "lovasz_bce"],
    lr_range=(1e-5, 5e-4),
    batch_sizes=[8, 16],
    study_name="segmentation_study",
    direction="minimize",
)

# Запуск оптимизации
optimizer.run(n_trials=20)

# Лучшие найденные параметры
best_params = optimizer.get_best_params()
print("Лучшие параметры:", best_params)

# Список всех studies в хранилище
optimizer.list_studies()

# Графики результатов (требуется optuna + matplotlib)
optimizer.plot_results()

# При необходимости удалить исследование:
# optimizer.delete_study("segmentation_study")