# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed (переезд сегментации из `lazy/` в `tasks/segmentation/`)
- **`SegmentationNet` переехал в `fast_ml_tools/tasks/segmentation/`** (пакет):
  `net.py` (сам класс, бывш. `lazy/lazy.py`), `augmentations.py`,
  `inference.py` (`InferenceMixin`), `onnx.py` (`OnnxExportMixin`),
  `optuna.py` (`SegmentationOptuna`). `tasks/segmentation.py` стал пакетом:
  TaskSpec + builder на месте, `SegmentationNet`/`LazyNet` реэкспортируются
  лениво (PEP 562) — `import fast_ml_tools` по-прежнему не тянет torch.
- **`fast_ml_tools/lazy/` стал shim-пакетом**: модули — тонкие реэкспорты из
  `tasks/segmentation`; импорты вида `from fast_ml_tools.lazy.lazy import LazyNet`
  продолжают работать. Новый код должен использовать
  `fast_ml_tools.tasks.segmentation` (или корень `fast_ml_tools`).

### Changed (унификация имён задачи сегментации)
- **`LazyNet` → `SegmentationNet`**: основное имя класса задачи сегментации —
  `SegmentationNet` (историческое `LazyNet` сохранено как alias — публичный API
  не сломан). Аналогично переименованы `LazyNetOptuna` → `SegmentationOptuna`
  и `TrainConfig.from_lazy_net()` → `TrainConfig.from_net()` (alias'ы сохранены).
- Дефолтный `study_name` у `SegmentationOptuna`: `"lazynet_seg"` →
  `"segmentation_seg"` (старые Optuna-исследования с прежним именем не
  подхватываются автоматически).
- Документация, тесты и примеры приведены к новым именам.

### Changed (декомпозиция тяжёлых модулей)
- **`lazy/lazy.py`** (729 → 456 строк): вспомогательная логика вынесена в
  связные подмодули пакета `lazy/` — `augmentations.py` (подбор пайплайнов
  аугментаций + `build_augmentations`), `onnx.py` (`OnnxExportMixin`),
  `inference_api.py` (`InferenceMixin`: predict/visualize-делегаты).
  Публичные имена (`_norm_from_augmentation`, `resolve_augmentation`,
  `identity_collate`, `LazyNet`, `SegmentationNet`) реэкспортированы —
  обратная совместимость сохранена.
- **`ml/datasets/multi_dirs.py`** (640 → 52 строки, shim реэкспортов):
  декомпозирован на `pairing.py` (сбор пар «изображение-маска»),
  `crops.py` (тайлы/кропы), `base.py` (`TiledPairsDataset` — дедупликация
  идентичных `__getitem__`/`set_epoch`/`__len__` у `MultiDirsDataset` и
  `MultiDirsDatasetFromSamples`), `datasets.py`, `samplers.py`, `split.py`.
  Дублирование логики сбора пар из папок (в `MultiDirsDataset` и
  `create_train_val_datasets_from_multiple_dirs`) устранено.
- **Окружения**: оставлено одно — `.venv` (uv); legacy `venv/` и `venv2/`
  удалены.

### Changed (усиление после архитектурного ревью)
- **Реестры**: явный контракт фабрик через метаданные `contract="ctx"` /
  `contract="legacy"` (приоритетнее эвристики сигнатуры); `overwrite=True`
  для повторной регистрации имени (с сбросом кэша строковых импортов)
- **Безопасная загрузка весов**: единый `safe_torch_load()` (`engine.py`) —
  `weights_only=True` по умолчанию, fallback с предупреждением; применён в
  `Engine.load_checkpoint`, `LazyNet.load_weights`, `ClassificationNet`
- **`Engine`**: ошибка метрики → `NaN` (ранее молчаливый `0.0`); аккумуляция
  лосса тензором — без GPU-синхронизации на каждый батч
- **Классификация**: предупреждение при валидации на train (без `val_dir`)
- **Тест-страж**: дефолты `SegmentationConfig` ↔ сигнатура `LazyNet`
  (`tests/test_config_consistency.py`) — расхождение больше не пройдёт молча
- **CI**: `.github/workflows/ci.yml` (ruff + pytest); ruff/mypy добавлены
  в dev-зависимости (`pyproject.toml`)
- Новые тесты: `tests/test_registry_contract.py`, `tests/test_safe_torch_load.py`

### Added (V3 — см. REFACTORING_V3.md)
- **Engine v2** (`engine.py`): опциональная валидация (`val_loader=None` — best
  по train_loss), `gradient_accumulation_steps`, per-epoch scheduler
  (ReduceLROnPlateau шагает по метрике, остальные — по эпохе),
  `BatchHandler.process()` → `(loss, None, None)` для сценариев без пары
  «выход/цель» (LLM/VAE/diffusion), ленивый импорт torch внутри модуля
- **`FastModel.fit()` / `FastModel.predict()`** — контракт задачи зафиксирован
  в базовом классе; `fml.predict()` зовёт канонический `predict()`
  (с fallback на `predict_folder()`)
- **`TaskSpec.defaults`** — дефолты гиперпараметров задачи; порядок мержа:
  `defaults < config/autodetect < явные overrides`
- **Реестр детекторов форматов** (`data/detectors.py`): `FormatDetector` +
  `register_detector(priority)`; встроенные форматы (ImageFolder, `imgs/`+`masks/`,
  маски суффиксом) зарегистрированы как детекторы; новые форматы (COCO, YOLO,
  pose-JSON) добавляются плагином без правки ядра
- **`SegmentationConfig`** — датакласс-схема сериализуемых параметров
  сегментационного запуска: единственный источник правды, `_CONFIG_FIELDS`
  выводится из него; `TrainConfig.from_lazy_net()` сериализует через
  `_config_params()` (работает для любой задачи)
- **`fml.run()` + `fast-ml run`** — one-liner «кинул папку и ушёл»:
  train → fit → predict; `name=` собирает артефакты в `runs/<name>/`;
  возвращает словарь путей (`model_path`, `config_path`, `predictions`)
- **`SegmentationNet`** — современное имя `LazyNet` (тот же класс; alias
  для обратной совместимости)
- **Метаданные обучения** (`run_meta.py`): `fit()` автоматически сохраняет
  `run_metadata.json` рядом с весами — timestamp, версии библиотеки/Python/torch,
  git-коммит, устройство, размеры датасетов, best loss, метрики финальной эпохи,
  длительность; отключается `auto_save_metadata=False`; `fml.run()` возвращает
  `metadata_path` в результате
- **uv**: `[dependency-groups] dev` (PEP 735) в `pyproject.toml` + лок-файл
  `uv.lock`; `uv sync --extra seg --group dev`, `uv run pytest`, `uv run fast-ml`
- Тесты: `test_v3.py` (11 тестов), `test_run_meta.py` (4 теста; всего 132)

### Fixed (V3)
- Двойная вложенность `run_config.json` при заданном `base_dir`/`name`:
  `fit(auto_save_config=True)` повторно резолвил уже нормализованный путь
  (сегментация и классификация)

### Added
- **Единый контракт задач** (`fast_ml_tools/protocol.py`): `FastModel` — базовый класс
  всех объектов, возвращаемых `fml.train()` (`config`, `save_config()`, `_resolve()`).
  `LazyNet` и `ClassificationNet` наследуют его; у обеих задач появился алиас
  `predict()` (= `predict_folder()`) и сериализуемый конфиг запуска
  (классификация раньше конфиг не сериализовала)
- **Генерик тренировочный цикл** (`fast_ml_tools/engine.py`): `Engine` — epoch loop,
  early stopping, checkpoint/resume, AMP, seed, логирование, доп. статистика батча
  (`extra_stats_fn`). `ClassificationTrainer` переписан как компактная спецификация
  поверх `Engine` (композиция); публичный API сохранён
- **Метаданные реестров**: `register(..., task=...)`, `get_metadata(name)`,
  фильтр `available("model", task="classification")`; встроенные модели/лоссы/
  аугментации регистрируются ленивыми фабриками (torch/smp импортируются при
  первом создании объекта, а не при импорте пакета)
- **Автоопределение данных** (`fast_ml_tools/data/`): `detect_data()` + `DataSpec` —
  формат и задача выводятся по структуре папки (ImageFolder / `imgs/`+`masks/` /
  маски суффиксом). `fml.train("data/")` и `fml.train(data="data/")` работают
  без ручного декларирования формата
- Тесты: `test_engine.py`, `test_autodetect.py`, `test_protocol.py`,
  `test_light_import.py` (21 новый тест; всего 97)

### Changed
- **Лёгкое ядро**: `import fast_ml_tools` больше не импортирует torch/cv2/smp/
  albumentations — тяжёлые классы (`LazyNet`, `LazyNetOptuna`, `SegmentationPredictor`,
  `ClassificationNet`) подгружаются лениво через `__getattr__` (PEP 562).
  Базовые зависимости урезаны до `numpy`+`tqdm`; каждый extras (`[seg]`/`[classify]`)
  теперь содержит полный стек для своей задачи, включая torch
- `tasks/classification.py`: torch/cv2 переносятся внутрь методов — модуль задач
  лёгкий на импорте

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