"""
Препроцессинг данных.

Показывает утилиты из ``fast_ml_tools.preprocessing``:

  * ``process_json_to_mask`` — конвертация CVAT-аннотаций (JSON) в маски;
  * ``merge_masks`` — объединение двух масок для каждого изображения;
  * bbox-утилиты — bounding box по маске и перевод в YOLO-формат.

    python examples/preprocessing.py
"""

from fast_ml_tools.preprocessing import (
    process_json_to_mask,
    merge_masks,
    get_mask_bbox,
)

BASE_DIR = r"path_to_directory/"  # <- укажите путь к своим данным

# ---------------------------------------------------------------------------
# 1. CVAT JSON -> бинарные маски
# ---------------------------------------------------------------------------
process_json_to_mask(
    json_path=BASE_DIR + "annotations/Train.json",
    originals_dir=BASE_DIR + "images/",
    output_dir=BASE_DIR + "masks/",
    label_id=12,          # ID метки в аннотации
    with_postfix=False,   # True -> имена вида 'image_name_mask.png'
)

# ---------------------------------------------------------------------------
# 2. Объединение двух масок для каждого изображения
# ---------------------------------------------------------------------------
merge_masks(
    input_folder=BASE_DIR + "masks/",
    prefix1="mask_4",     # префикс первой маски
    prefix2="mask_6",     # префикс второй маски
    output_folder=BASE_DIR + "masks_merged/",
)

# ---------------------------------------------------------------------------
# 3. Bounding box по маске
# ---------------------------------------------------------------------------
# get_mask_bbox(mask) -> (x, y, w, h) по бинарной маске (H, W).
# Также доступны: expand_bbox, get_expanded_heart_bbox, bbox_to_yolo_format
# (см. fast_ml_tools/preprocessing/bbox.py).