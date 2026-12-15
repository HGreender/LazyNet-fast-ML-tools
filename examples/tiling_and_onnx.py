"""
Тайлинг для больших изображений и экспорт в ONNX.

Тайлинг разбивает изображения на перекрывающиеся тайлы, что позволяет
обучать и запускать инференс на изображениях большего размера, чем
``image_size`` модели. Вероятности в зонах перекрытия объединяются
(``tile_stitch_mode``: ``mean`` — усреднение, ``max`` — максимум).

    python examples/tiling_and_onnx.py
"""

import cv2
from fast_ml_tools import LazyNet

BASE_DIR = r"path_to_directory/"  # <- укажите путь к своим данным

model = LazyNet(
    model_name="efficientnetb4_unet",
    loss_name="dice_focal",
    train_img_dirs=[BASE_DIR + "images/"],
    train_mask_dirs=[BASE_DIR + "masks/"],
    image_size=(512, 512),
    # --- Тайлинг ---
    tile_size=512,             # размер тайла
    tile_stride=0.5,           # шаг как доля от tile_size -> перекрытие 50%
    tile_mode="random",        # режим нарезки при обучении
    tile_stitch_mode="mean",   # объединение перекрытий при инференсе
    tile_pad_value=0,          # значение дополнения краёв тайлов
    epochs=10,
    batch_size=8,
    classes=["target"],
)

model.fit(
    save_model_path="./runs/tiling_model.pth",
    save_logs_path="./runs/tiling_logs.json",
)

# Инференс одного большого изображения с включённым тайлингом
model.predict_single(
    image_path="./data/large_image.png",
    threshold=0.5,
    use_tiling=True,
    save_mask_path="./out/large_mask.png",
)

# Предсказание по numpy-массиву (RGB) — удобно для интеграции в свой пайплайн
image_rgb = cv2.cvtColor(cv2.imread("./data/image.png"), cv2.COLOR_BGR2RGB)
mask, prob_map = model.predict_image(
    image_rgb, threshold=0.5, return_probabilities=True
)
print("mask:", mask.shape, "| prob_map:", prob_map.min(), "->", prob_map.max())

# Экспорт в ONNX
model.export_to_onnx(
    onnx_path="./runs/model.onnx",
    input_shape=(1, 3, 512, 512),
    opset_version=17,
)