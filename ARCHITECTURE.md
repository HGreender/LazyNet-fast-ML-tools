# Архитектура fast-ml-tools

## Суть проекта

«Кинул папки — выбрал задачу и модель — получил результат». Минимум кода
для пользователя, максимум возможностей для расширения: разные архитектуры
(UNet, UNet++, ViT/SegFormer и др.) и задачи (сегментация, классификация,
pose, VAE, diffusion, LLM).

## Текущее состояние (до рефакторинга)

**Сильные стороны:**
- Правильный UX-инстинкт: `SegmentationNet(model_name, loss_name, dirs) → fit() → predict_folder()`.
- Хорошая декомпозиция утилит: тайлинг, метрики, лоссы, аугментации, датасеты.
- Smoke-тест установки, Optuna-интеграция, экспорт в ONNX.

**Проблемы:**
1. `SegmentationNet` — God-объект (~1100 строк): в одном конструкторе создание модели,
   датасеты, лоадеры, оптимизатор, scheduler, трейнер, инференс, визуализация, ONNX.
2. Жёстко зашитые `MODEL_FACTORIES`/`LOSS_FACTORIES` в `lazy.py`: добавить
   модель = править ядро (нарушение OCP).
3. Задача «сегментация» проставлена эвристиками по коду: `Trainer` предполагает
   батч `(images, masks)`, `sigmoid`, `isinstance`-диспетчер метрик.
4. Тяжёлые зависимости в base-install: `import fast_ml_tools` тянет torch, smp,
   optuna, pycocotools, albumentations.
5. Дублирование: инференс-логика в `_predict_mask` / `predict_single` /
   `predict_folder`; `visualize_heatmap_contours` ≈ `visualize_folder_heatmaps`;
   `SegmentationOptuna` дублирует ~30 параметров конструктора `SegmentationNet`.
6. Конфиг не сериализуется — запуск нельзя сохранить/воспроизвести.

## Целевая архитектура

```
fast_ml_tools/
├── registry.py        # Registry + ModelContext: декларативные "module:attr"-фабрики,
│                      # create(name, ctx), info(), метаданные task/in_channels  [ЯДРО]
├── engine.py          # Engine — ЕДИНЫЙ генерик-цикл: BatchHandler, callbacks,
│                      # early stop, checkpoint/resume, AMP, seed, Optuna-прuning   [ЯДРО]
├── data_module.py     # DataModule — единый контракт загрузки данных (датасеты +
│                      # лоадеры): SegmentationDataModule / ClassificationDataModule [ЯДРО]
├── tasks/             # TaskSpec — описание задачи + builder                      [ЯДРО]
│   ├── base.py
│   ├── segmentation/      # SegmentationNet + TaskSpec + Optuna
│   └── classification.py  # ImageFolder + torchvision, лосс через реестр
├── api.py             # фасад: train/load/predict/from_config/available/info/register_*
├── cli.py             # fast-ml: train/predict/list/info (argparse, ленивый импорт)
├── inference.py       # SegmentationPredictor — единый пайплайн инференса         [ЯДРО]
├── config.py          # TrainConfig — сериализуемый конфиг запуска                [ЯДРО]
├── plugins.py         # discover_plugins() — entry points сторонних пакетов       [ЯДРО]
└── ml/                # datasets, losses, metrics, augmentations, utils, models   [ЛЕГАСИ]
```

Задача — не God-объект, а композиция: `DataModule → ModelSpec → Engine ← Predictor`,
связанные `TaskSpec`, поверх тонкая обёртка (`SegmentationNet` / `ClassificationNet`).
Новая задача должна укладываться в ~150 строк без правки ядра.

### Ключевые идеи

1. **Реестры (`registry.py`)** — единственная точка расширения. Новая модель
   или лосс добавляется декоратором из пользовательского кода, без правки ядра:

   ```python
   import fast_ml_tools as fml

   @fml.register_model("my_vit_unet", aliases=["vit-unet"])
   def my_vit_unet(classes, activation=None):
       ...  # -> nn.Module
   ```

2. **Задача = `TaskSpec`** (`tasks/base.py`): имя, дефолтные модель/лосс и
   `builder(model, loss, **kwargs)`, возвращающий объект с `fit()`/`predict_*()`.
   Новая задача (pose, classification, diffusion, LLM) добавляется своим
   TaskSpec + builder'ом над своим трейнером — ядро не меняется:

   ```python
   from fast_ml_tools import register_task
   from fast_ml_tools.tasks import TaskSpec

   register_task("pose")(TaskSpec(
       name="pose",
       default_model="hrnet_w32",
       default_loss="wingloss",
       builder=build_pose,   # своя обёртка над своим трейнером
   ))
   ```

3. **Фасад (`api.py`)** — минимум кода для пользователя:

   ```python
   import fast_ml_tools as fml

   # обучение
   net = fml.train(task="segmentation", model="efficientnetb4_unet++",
                   train_img_dirs=["imgs"], train_mask_dirs=["masks"])
   net.fit()

   # инференс одной строкой
   fml.predict("best_model.pth", "new_images/", "out/")

   # что вообще есть
   fml.available("model"); fml.available("task"); fml.available("loss")
   ```

4. **Ленивые импорты / extras** (ВЫПОЛНЕНО): `pip install fast-ml-tools[seg]`,
   `[classify]`, `[tune]`; тяжёлые импорты — внутри builder'ов (уже так в
   `tasks/segmentation.py` и `tasks/classification.py`, где torchvision и
   albumentations импортируются лениво).

5. **Сериализуемый конфиг** (ВЫПОЛНЕНО): `TrainConfig`-датакласс с
   `save()`/`load()` (JSON) и `build()` для восстановления запуска.
   `SegmentationNet.save_config()` и `fml.from_config()` — воспроизводимость запусков.

## План миграции (по фазам)

### Фаза 1 — каркас реестров и фасада (ВЫПОЛНЕНО)
- `registry.py`, `tasks/`, `api.py`, декораторы `register_*`.
- `SegmentationNet` резолвит имена моделей/лоссов через реестры (fallback после
  legacy-словарей — полная обратная совместимость).
- Фасад `train()/load()/predict()/available()`.
- Тесты `tests/test_registry_api.py`.

### Фаза 2 — разгрузка SegmentationNet (ВЫПОЛНЕНО)
- Инференс вынесен в `SegmentationPredictor` (`inference.py`): единый путь
  preprocess → forward → postprocess. `predict_single`/`predict_folder`/
  `_predict_mask`/визуализации — тонкие обёртки-делегаты (сигнатуры сохранены).
- Дубли `visualize_heatmap_contours`/`visualize_folder_heatmaps` сведены к
  общему `SegmentationPredictor.draw_contours` + `visualize_path`/`visualize_folder`.
- `SegmentationOptuna`: принимает параметр `factory` (SegmentationNet-совместимая фабрика)
  вместо жёсткой привязки к `SegmentationNet`.
- `isinstance`-диспетчер метрик в `Trainer.validate()` заменён на адаптеры
  `make_metric_updater()` (специфика формата — в самих метриках).

### Фаза 3 — конфиг и воспроизводимость (ВЫПОЛНЕНО)
- Датакласс `TrainConfig` (`config.py`) с `save()`/`load()` (JSON) и `build()`.
- `SegmentationNet.save_config()` — снимок параметров запуска; `fml.from_config()` —
  восстановление объекта через фасад.

### Фаза 4 — новые задачи и лёгкие extras (ВЫПОЛНЕНО)
- `tasks/classification.py`: `ClassificationNet` + `ClassDirsDataset` +
  компактный `ClassificationTrainer` + torchvision-модели (resnet18/50,
  efficientnet_b0, mobilenet_v3_small). Регистрируется как задача `classification`.
- Task-specific extras в `pyproject.toml`: `[seg]`, `[classify]`, `[tune]`.
- Плагин-обнаружение через `importlib.metadata` entry points (`plugins.py`,
  группа `fast_ml_tools`): сторонние пакеты регистрируют модели/задачи
  автоматически при импорте.

### Фаза 5 — унификация цикла и максимализм фасада (ВЫПОЛНЕНО)

Цель фазы: максимально сблизиться к «кинул папку — получил результат» и
свести дублирование к нулю.

- **Единый тренировочный цикл.** `ml/trainer/Trainer` **удалён**. Сегментация
  (`SegmentationNet`) и классификация (`ClassificationNet`) обучаются на общем
  `Engine` (`engine.py`). В Engine встроены: `BatchHandler` (генеричность по
  формату батча: дефолт `(images, targets)`, свой обработчик — для LLM/VAE/
  diffusion), callbacks (`Callback.on_epoch_end` и др.), early stopping,
  checkpoint/resume, AMP, seed, логирование и **Optuna-прuning**
  (`fit(..., optuna_trial=trial)`) + **resume из логов** (`fit(..., resume_from=)`).
  Публичные сигнатуры `SegmentationNet.fit` / `fit_with_optuna` сохранены.
- **Декларативный реестр.** `Registry` научился: строковые фабрики
  `"module:attr"` с ленивым импортом, метод `create(name, ctx)` с адаптацией
  контракта (`factory(ctx)` — новый стиль, `factory(classes, activation)` —
  legacy), `info(name)`, метаданные `task`/`in_channels`/`pretrained`.
  Встроенные модели/лоссы/аугментации регистрируются декларативно из `api.py`.
- **Ранняя валидация task↔model.** `fml.train()` отсекает несовместимую модель
  до обучения (по метаданным `task`), а не на первом forward.
- **Магия весов.** `fit(auto_save_config=True)` кладёт `run_config.json` рядом
  с весами; `fml.predict(weights, input, out)` восстанавливает задачу и все
  параметры запуска из него — `task`/`model` указывать не нужно. Классификация
  сериализует `classes`/`loss_name`, поэтому predict работает и без исходных данных.
- **Честный лосс классификации.** `ClassificationNet` больше не хардкодит
  `CrossEntropyLoss`: `loss_name` резолвится через `LOSS_REGISTRY`
  (`cross_entropy` зарегистрирован), `build_classification` передаёт `loss`.
- **CLI `fast-ml`.** `train` / `predict` / `list` / `info` на `argparse`
  (без новых зависимостей), ленивый импорт тяжёлого стека. Скрипт зарегистрирован
  в `pyproject.toml`.

## Обратная совместимость

`SegmentationNet` и `SegmentationOptuna` полностью рабочи как раньше; реестры и фасад —
надстройка. Legacy-словари `MODEL_FACTORIES`/`LOSS_FACTORIES` в `lazy.py`
**удалены** (фаза 2): их записи перенесены в реестры из `api.py`, которые
теперь — единственная точка правды для встроенных и кастомных имён.
`SegmentationNet` резолвит модели/лоссы только через `MODEL_REGISTRY`/`LOSS_REGISTRY`;
`SegmentationOptuna` по умолчанию берёт пространства поиска из тех же реестров.
Публичные имена `SegmentationNet`/`SegmentationOptuna` и сигнатуры их методов инференса
сохранены — старый код продолжает работать без изменений.

**Удалено в фазе 5:** внутренний модуль `ml/trainer/` (класс `Trainer`). Это
была деталью реализации, а не публичным API: обучение шло через `SegmentationNet.fit`,
который теперь использует `Engine`. Optuna-прuning и resume из логов сохранены
(переехали в `Engine.fit` как `optuna_trial=` / `resume_from=`), поэтому
`SegmentationOptuna` и сценарии продолжения обучения не затронуты.

## Усиление после ревью (hardening)

По итогам архитектурного ревью внесены усиливающие правки (hardening),
не меняющие публичное поведение:

- **Явный контракт фабрик реестра.** Метаданные записи `contract="ctx"` /
  `contract="legacy"` приоритетнее эвристики сигнатуры: фабрика со случайным
  параметром по имени `classes` больше не классифицируется неверно
  (`registry.py`, тесты `tests/test_registry_contract.py`).
- **`overwrite=` в реестрах.** Повторная регистрация имени (плагин, hot-reload)
  разрешается явным флагом; кэш строковых импортов сбрасывается при замене.
- **Безопасная загрузка весов.** Единый `safe_torch_load()` (`engine.py`):
  `weights_only=True` по умолчанию (чужой `.pth` не выполняет произвольный
  pickle), fallback с предупреждением для нестандартных чекпоинтов. Используется
  в `Engine.load_checkpoint`, `SegmentationNet.load_weights`, `ClassificationNet`.
- **Метрики при ошибке — NaN, а не 0.0.** Ноль мог молча быть принят за
  реальное значение; теперь в логах явно `NaN` + сообщение об ошибке.
- **Аккумуляция лосса тензором в `Engine`.** `loss.item()` на каждый батч
  вызывал GPU-синхронизацию на каждом шаге; теперь одна синхронизация на эпоху.
- **`SegmentationConfig` — единственный источник дефолтов запуска.** Конструктор
  `SegmentationNet` выводит дефолты из схемы (`segmentation_defaults()`), дублирование
  дефолтов «конструктор ↔ схема» устранено (заодно исправлен разделяемый мутабельный
  дефолт `classes` — теперь копия на экземпляр). Тест-страж
  (`tests/test_config_consistency.py`) сверяет *эффективные* дефолты объекта,
  собранного по умолчанию, со схемой — расхождение — ошибка CI, а не молчаливый баг.
  Конструирование из конфига: `SegmentationNet.from_config(cfg, **overrides)`
  (принимает `SegmentationConfig` или dict; неизвестные поля — явная ошибка).
- **Предупреждение о валидации на train** (классификация без `val_dir`).
- **CI** (`.github/workflows/ci.yml`): ruff + pytest на push/PR; ruff и mypy
  объявлены в dev-зависимостях (`pyproject.toml`).

## Известные ограничения

- **Нет распределённого обучения (DDP / multi-GPU).** `Engine` работает на
  одном устройстве; масштабирование — вне текущего scope (один GPU + AMP +
  gradient accumulation покрывают типичные сценарии).
- **Реестры — глобальное мутабельное состояние.** Повторная регистрация имени
  по умолчанию запрещена (`ValueError`); для замены записи — `overwrite=True`.
- **Фабрики без явного контракта** адаптируются эвристикой сигнатуры; для
  нестандартных фабрик задавайте `contract=` явно.
- **Валидация на train** (классификация без `val_dir`) — упрощённый режим:
  переобучение не детектируется; библиотека печатает предупреждение.
- **`weights_only=False` fallback** в `safe_torch_load` выполняет pickle:
  загружайте чекпоинты только из доверенных источников.