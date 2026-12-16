# REFACTORING V3 — переосмысление архитектуры

Предложение после анализа кода (декабрь 2026). Фазы 1–5 (см. ARCHITECTURE.md)
выполнены и в целом сделаны правильно. V3 — не переделка, а добивание трёх
вещей: **конфиг как единственный источник правды**, **честный контракт задачи**
и **расширение на не-vision задачи (LLM/VAE/diffusion) без переписывания Engine**.

## 1. Суть проекта

«Кинул папку → выбрал задачу и модель → получил результат». Минимум кода у
пользователя, максимум точек расширения (модели, лоссы, задачи, аугментации) —
через реестры и фасад. Это правильный инстинкт: библиотека продаёт не
функции, а *отсутствие кода*.

## 2. Что уже сделано хорошо (не трогать)

- **Реестры** (`registry.py`) с метаданными `task`/`in_channels`, ранняя
  валидация task↔model, `available()`/`info()` — правильная точка расширения.
- **Фасад** `fml.train()/predict()/from_config()` + «магия весов»
  (`run_config.json` рядом с весами) — то самое «минимальное количество кода».
- **Автоопределение** формата папки (`data/autodetect.py`) — киллер-фича
  «кинул папку» в чистом виде.
- **Единый Engine** с `BatchHandler`, callbacks, AMP, early stopping,
  resume, Optuna-прuning — дедупликация сегментации и классификации.
- **Лёгкое ядро + extras** (`[seg]`, `[classify]`, `[tune]`), ленивые импорты.
- **Плагин-обнаружение** через entry points (`plugins.py`).

## 3. Ключевые проблемы (что видно в коде)

### P1. Параметры дублируются в четырёх местах — главный долг

Один параметр сегментации (например, `tile_stitch_mode`) сегодня живёт в:

1. конструкторе `LazyNet.__init__` (~35 параметров, lazy.py);
2. `_CONFIG_FIELDS` в `config.py` (захардкожен список имён атрибутов);
3. конструкторе `SegmentationDataModule` (21 keyword-параметр, дзеркалит
   LazyNet один-в-один);
4. пространстве поиска `LazyNetOptuna` (ещё ~30 параметров).

Добавить параметр = править 4 файла + тесты. Это прямое нарушение DRY и
главная причина, почему `LazyNet` всё ещё 705 строк, хотя «разгрузка»
заявлена как выполненная.

### P2. Контракт `FastModel` слишком слаб

`protocol.FastModel` фиксирует только `config`/`save_config()`. Но `fit()` и
`predict_folder()` у `LazyNet` и `ClassificationNet` семантически различаются,
а `fml.predict` жёстко зовёт `predict_folder`. Фасад и CLI не могут быть
по-настоящему генеричными для новой задачи, пока контракт не включает
`fit()`/`predict()`.

### P3. `Engine` не готов к заявленным задачам (LLM, VAE, diffusion)

- `BatchHandler.process()` возвращает `(loss, outputs, targets)` — у LLM нет
  targets, у VAE loss = recon + KL, у diffusion сэмплируется timestep.
  Контракт «пара (images, targets)» зашит в `ImageBatchHandler`,
  `extra_stats_fn(outputs, targets)`, усреднение лосса.
- `val_loader` обязателен (`self.validate()` зовётся каждый epoch без
  проверки `None`) — у VAE/LLM валидации часто нет.
- `scheduler.step(val_loss)` захардкожен под ReduceLROnPlateau; cosine/one-cycle
  шагают по эпохе, а не по метрике.
- Нет gradient accumulation — для LLM/diffusion это must-have.
- `engine.py` импортирует torch на уровне модуля, хотя объявлен «ядром»
  (лёгким). Мелочь, но ломает заявленную инвариантность.

### P4. Магия инспекции сигнатур в `_call_factory`

Адаптация «`"ctx" in params` / `"classes" in params`» умна, но хрупка:
ломается на `functools.partial`, обёртках, C-объектах. Для нового кода нужен
один явный контракт; legacy-адаптер — это shim со сроком жизни, а не
постоянная часть API.

### P5. `autodetect.py` — if/else цепочка

Новый формат (COCO, YOLO-текст, pose-JSON, датасет с `meta.json`) добавляется
правкой ядра. Автоопределение — само по себе точка расширения, и она должна
таковой быть (детекторы в реестре, порядок проверки — метаданные).

### P6. Нет концепции «Run» как артефакта

Артефакты разбросаны: `lazy_data/models/best_model.pth`, `run_config.json`
(магия — только если он *рядом* с весами), логи отдельно. Пользователь не
видит целостную сущность «запуск».

### P7. Дефолты задачи зашиты в конструкторах классов

`epochs=100` у LazyNet, `epochs=10` у ClassificationNet, разные lr/batch_size —
живут в сигнатурах. `TaskSpec` имеет `default_model`/`default_loss`, но не
гиперпараметры. Для новой задачи (pose) снова придётся заново решать, где
живут дефолты.

### P8. `fml.predict` пересобирает полный тренировочный объект

`_restore_run` строит `LazyNet` целиком (аугментации, тайлинг, всё) ради
инференса. Работает, но концептуально смешивает «train config» и «deploy
config»; инференс-путь должен быть дешевле и не зависеть от тренировочных
настроек (кроме preprocessing/архитектуры).

### P9. Naming-долг

`LazyNet` — историческое имя; в новой архитектуре это «модель задачи
сегментации». `lazy/` как пакет-контейнер сегментации путает с ленивыми
импортами.

## 4. Целевая архитектура V3

```
fast_ml_tools/
├── api.py              # фасад (без изменений по духу) + fml.run()
├── registry.py         # + детекторы форматов данных как сущность реестра
├── protocol.py         # FastModel: config + fit() + predict() — полный контракт
├── engine.py           # training_step/validation_step контракт; val опционален;
│                       # grad accumulation; scheduler per-epoch; torch — лениво
├── config.py           # TrainConfig строится ТОЛЬКО из FastModel._config_params()
├── run.py              # Run — папка запуска: weights/, config.json, logs/, preds/
├── data/
│   ├── autodetect.py   # оркестрация: detect_data() перебирает детекторы
│   └── detectors.py    # ImageFolderDetector, MaskSuffixDetector, ... (расширяемо)
├── tasks/
│   ├── base.py         # TaskSpec + defaults: dict (гиперпараметры задачи)
│   ├── segmentation.py # SegmentationNet (бывш. LazyNet) + SegmentationConfig
│   └── classification.py
└── zoo/                # [НОВОЕ] пресет-пакеты моделей (отдельный extras/пакет)
```

Отдельный пакет `fast-ml-tools-zoo` (или extras `[zoo]`): timm-бэкбоны,
SegFormer/SegNeXt (HF), hrnet (mmpose/ultralytics), diffusers, transformers.
Ядро не растёт — «зверинец» живёт в пакете, регистрирующем модели через
уже существующий механизм entry points.

## 5. Ключевые решения

### R1. Config-датакласс как единственный источник правды (лечит P1)

```python
@dataclass
class SegmentationConfig:
    model_name: str | None = None
    loss_name: str | None = None
    train_img_dirs: list[Path] = ...
    # ... все параметры сегментации — одно место
```

- `LazyNet.__init__(config: SegmentationConfig | None = None, **overrides)` —
  старые kwargs сохраняются (шим: `**kwargs -> config`), новый код передаёт
  конфиг целиком.
- `SegmentationDataModule(config)` вместо 21 kwargs.
- `TrainConfig.from_lazy_net` + `_CONFIG_FIELDS` **удаляются**: конфиг
  сериализуется из `_config_params()` (уже есть в `FastModel`!) через
  `dataclasses.asdict`.
- `LazyNetOptuna` строит пространство поиска из полей конфига (тип →
  распределение), а не из дублирующего списка параметров.

Эффект: новый параметр = одна строка в датаклассе. Четыре правки → одна.

### R2. FastModel = fit + predict + config (лечит P2)

```python
class FastModel:
    task: str
    def fit(self, save_path=None, **kwargs) -> FitResult: ...
    def predict(self, input_dir, output_dir=None, **kwargs): ...  # канон
    def predict_folder(self, ...): return self.predict(...)       # alias
    @property
    def config(self) -> TrainConfig: ...
```

`fml.predict` и CLI зовут только `predict()` — новая задача автоматически
получает «магию весов» и CLI без доп. кода.

### R3. Engine: контракт training_step/validation_step (лечит P3)

Заменить `BatchHandler.process -> (loss, outputs, targets)` на:

```python
class BatchHandler:
    def training_step(self, model, batch) -> torch.Tensor: ...      # loss
    def validation_step(self, model, batch) -> tuple[Tensor, dict]: # (loss, metrics)
    def batch_size(self, batch) -> int: ...
```

- `val_loader=None` → эпоха без валидации, best по train_loss (или по
  кастомной метрике из callbacks).
- `scheduler.step` — по эпохе; режим ReduceLROnPlateau остаётся через
  обёртку, шагающую по выбранной метрике.
- `gradient_accumulation_steps` — 5 строк в `_run_epoch`.
- torch-импорты в engine — ленивые (внутри методов/конструктора), как
  обещано для ядра.

`ImageBatchHandler` остаётся дефолтом; LLM/VAE/diffusion пишут свой handler
без касания Engine.

### R4. Реестр детекторов форматов (лечит P5)

```python
@fml.register_detector(priority=10)
class CocoDetector(FormatDetector):
    def match(self, root: Path) -> DataSpec | None: ...
```

`detect_data()` перебирает детекторы по priority. Ядро знает только про
оркестрацию; форматы (COCO, YOLO, pose-JSON) добавляются плагином.

### R5. Run как артефакт (лечит P6)

```python
run = fml.train("data/", name="exp1")     # → runs/exp1/
run.fit()                                  # runs/exp1/{best.pth, config.json, logs.json}
fml.predict("runs/exp1/best.pth", "new/", "runs/exp1/preds/")
```

`Run` — тонкая прослойка над `base_dir` + соглашением о структуре папки.
«Магия весов» сохраняется (run_config.json рядом с весами), но появляется
и явный путь.

### R6. TaskSpec.defaults (лечит P7)

```python
TaskSpec(name="pose",
         default_model="hrnet_w32",
         defaults={"epochs": 50, "lr": 2e-4, "batch_size": 16})
```

`fml.train()` мержит: `defaults < config.params < явные overrides`.
Новая задача получает осмысленные дефолты из одного места.

### R7. Явный контракт фабрик + shim (лечит P4)

Новый код: только `factory(ctx)`. Инспекция сигнатур остаётся как
`_legacy_adapter` с DeprecationWarning и планом удаления после того, как
все встроенные фабрики переведены на `ctx` (сегодня их ~10, работа на час).

### R8. fml.run() — максимальный one-liner (развивает суть)

```python
fml.run("data/")   # = train + fit + predict(test_dir) + отчёт
```

CLI: `fast-ml run data/ --model efficientnetb4_unet++ --epochs 10`.
Для «кинул папку и ушёл» это финальная точка: пользователь видит результат,
а не объект.

## 6. План миграции (фазы, каждая — отдельный PR с зелёными тестами)

> **Статус (2026-12-15):** фазы A (частично), B, C, D, F выполнены —
> 128 тестов зелёные. Осталась фаза E (zoo + `factory(ctx)`).

- ✅ **Фаза A — конфиг-датаклассы** (R1): `SegmentationConfig` введён как
  схема-источник правды; `_CONFIG_FIELDS` выводится из него;
  `TrainConfig.from_lazy_net()` сериализует через `_config_params()`.
  *Осталось:* `LazyNet(config=...)` в конструкторе и перевод `LazyNetOptuna`
  на построение search space из полей конфига.
- ✅ **Фаза B — FastModel.fit/predict** (R2): `fit()`/`predict()` зафиксированы
  в базовом классе; `fml.predict()` зовёт канонический `predict()`.
- ✅ **Фаза C — Engine v2** (R3): опциональная валидация, grad accumulation,
  per-epoch scheduler, `(loss, None, None)` в `BatchHandler` для LLM/VAE/
  diffusion, ленивый torch. `ImageBatchHandler` — без изменений (совместим).
- ✅ **Фаза D — детекторы форматов + TaskSpec.defaults + Run** (R4–R6):
  `data/detectors.py` + `register_detector(priority)`; `TaskSpec.defaults`
  с мержем `defaults < config < overrides`; `name=` → `runs/<name>/`.
- ⏳ **Фаза E — zoo-пакет** (timm/SegFormer/HF/ultralytics через entry points)
  + перевод встроенных фабрик на `ctx` и включение legacy-shim'а (R7).
- ✅ **Фаза F — `fml.run()` + CLI `fast-ml run`** (R8), `SegmentationNet`
  как современное имя `LazyNet` (alias) — P9 закрыт.

## 7. Что сознательно НЕ делаем

- Не пишем свои ViT/diffusion/LLM-модели в ядре — только адаптеры к
  экосистемам (timm, HF, ultralytics) в zoo. Библиотека продаёт *интеграцию*,
  не реализацию архитектур.
- Не вводим YAML-конфиги «на вырост»: JSON + датакласс + `from_config` уже
  покрывают воспроизводимость; YAML — вопрос отдельного PR, если понадобится.
- Не ломаем публичный API: `LazyNet`, `LazyNetOptuna`, сигнатуры инференса —
  всё живёт через shim'и (как и в V2).
- Не усложняем Engine распределённым обучением (DDP): это отдельный
  пользовательский сценарий, его место — callbacks/плагин, а не ядро.