# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- 1-канальные модели (`efficientnet*_unet_1ch`) теперь обучаются «из коробки»: `LazyNet`
  определяет число входных каналов модели (`get_model_in_channels`) и автоматически
  переключается на grayscale-пайплайн аугментаций (`ToGray` + `Normalize` с 1-канальными
  mean/std), если используется дефолтная аугментация; `get_grayscale_imagenet_augmentation`
  теперь включает `ToGray` и работает от RGB-входа
- Понятная `ValueError` при несовпадении числа каналов аугментации и входных каналов
  модели (ранее всплывало «непонятной» ошибкой `Conv2d`)
- `fml.train(model=<nn.Module>)`: готовый экземпляр модели теперь передаётся билдеру
  задачи как есть (ранее ошибочно трактовался как имя в реестре)

## [0.2.0] - 2026-12-10

### Added

#### Tiling (тайлинг)
- Тайлинг для инференса на больших изображениях (`fast_ml_tools/ml/utils/tiling.py`)
- Улучшенный тайлинг и вынос `target_size` в параметры
- Режимы объединения перекрытий при тайлинге
- Тесты тайлинга (`tests/test_tiling.py`)

#### LazyNetOptuna
- Новый класс `LazyNetOptuna` для поиска гиперпараметров на основе Optuna
- Сохранение, загрузка, удаление studies и получение статистики по ним
- Сохранение чекпоинтов во время оптимизации
- Параметры `early_stopping_threshold_range` и балансировка классов
- Возможность передачи кастомных моделей и кастомных классов функций потерь
- Библиотеки для корректного построения графиков Optuna

#### Метрики
- Метрики IoU и Dice с визуализацией (на базе `torchmetrics`)
- Метрика ROC_AUC
- Метрика mAP

#### Функции потерь
- `FocalLoss`
- `DiceFocalLoss`
- `IoUFocalLoss`
- `LovaszBCELoss` (комбинированная Lovasz + BCE)

#### Аугментации
- Аугментации для манга-моделей
- Аугментации для сегментации лёгких (включая агрессивные)
- Gray-scale аугментации и загрузка 1-канальных моделей
- Параметр размера для `show_n_augmentations` и параметры визуализации аугментаций

#### Инференс и предсказания
- Пакетное предсказание по папке изображений
- Предсказание масок моделью с наложением (overlay) на изображение
- Параметр `save_overlay` в `LazyNet` и overlay в `predict_single`
- Heatmap-визуализация для одиночных изображений и папок
- Флаг визуализации для `predict_folder`
- Экспорт модели в ONNX (с настройкой `dynamic_axes`)

#### Обучение и трейнер
- Сохранение и загрузка чекпоинтов, загрузка логов обучения
- Early stopping
- `create_train_val_datasets` и `create_train_val_datasets_from_multiple_dirs` / `MultiDirsDataset` для обучения по нескольким директориям
- Attention в дефолтных моделях

#### Препроцессинг и утилиты
- Функции для работы с bounding box (`fast_ml_tools/preprocessing/bbox.py`)
- Утилита `merge_masks` для объединения масок
- Модуль `preprocessing` с `json_to_mask` (перенесён из `ml/utils`)
- Утилита для конкатенации изображений (`fast_ml_tools/visualization/concats.py`)
- Функция `get_device` в модуле `ml/utils`

#### Установка
- Проверка корректности установки пакета (`fast_ml_tools/check.py`, `tests/test_installation.py`)
- `ultralytics` в зависимостях (`pyproject.toml`)

### Fixed
- Sigmoid при инференсе
- Паддинг при тайлинге
- `merge_masks`
- Отрисовка логов обучения
- Параметр `positive_weight`
- Валидационные аугментации
- Параметры планировщика (scheduler)
- Размерность в `Trainer.validate()`
- Визуализация метрик после загрузки чекпоинта
- Добавлен try-except в `get_image_size_from_json`
- Убран синий цвет из визуализаций

### Changed
- Удалён класс `Inference` из `trainer.py`
- Удалены устаревшие классы и импорты
- Обновлены и дополнены примеры (`examples/`: новые ноутбуки по LazyNet, чекпоинтам, `process_json_to_mask`)
- `model_name`, `loss_name`, `train_img_dir`, `train_mask_dir` теперь опциональны (`None` по умолчанию)
- Исправлена установка пакета через pip

[0.2.0]: https://github.com/HGreender/MLTools/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/HGreender/MLTools/releases/tag/0.1.0