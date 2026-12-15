# Примеры использования

В этой папке собраны примеры работы с библиотекой `fast-ml-tools`.

## Скрипты (`.py`)

| Файл | Что показывает |
|------|----------------|
| [`quickstart.py`](quickstart.py) | Базовый цикл: обучение `LazyNet`, `predict_single`, `predict_folder`, графики |
| [`optuna_tuning.py`](optuna_tuning.py) | Поиск гиперпараметров через `LazyNetOptuna` |
| [`tiling_and_onnx.py`](tiling_and_onnx.py) | Тайлинг для больших изображений, `predict_image`, экспорт в ONNX |
| [`preprocessing.py`](preprocessing.py) | `process_json_to_mask`, `merge_masks`, bbox-утилиты |

## Ноутбуки (`.ipynb`)

| Файл | Что показывает |
|------|----------------|
| [`LazyNet_fit_inference.ipynb`](LazyNet_fit_inference.ipynb) | Обучение и инференс в интерактивном режиме |
| [`checkpoint_using.ipynb`](checkpoint_using.ipynb) | Сохранение/загрузка чекпоинтов, продолжение обучения |
| [`process_json_to_mask.ipynb`](process_json_to_mask.ipynb) | Конвертация CVAT JSON в маски |

## Быстрый старт

```python
from fast_ml_tools import LazyNet

model = LazyNet(
    model_name="efficientnetb4_unet",
    loss_name="dice_focal",
    train_img_dirs=["path/to/images/"],
    train_mask_dirs=["path/to/masks/"],
    classes=["target"],
)
model.fit()
model.predict_single("path/to/image.png")
```

> Все примеры используют пути-заполнители (`BASE_DIR`) — укажите пути к своим данным.