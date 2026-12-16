# Рефакторинг v2: переосмысление архитектуры fast-ml-tools

> **Статус: фазы A–E выполнены** (см. CHANGELOG, Unreleased). Реализованы:
> `protocol.FastModel`, `engine.Engine`, метаданные реестров + `available(kind, task=...)`,
> `data.detect_data()` + `fml.train("data/")`, лёгкое ядро (PEP 562) и урезанные
> base-зависимости. Осталось: миграция сегментационного `Trainer` на `Engine`
> (фаза B, отложена осознанно) и фаза F (третья задача-доказательство).
> Тесты: 97 passed.

> Продолжение `ARCHITECTURE.md`. Фазы 1–4 (реестры, фасад, TaskSpec, конфиг,
> плагины) выполнены и задают правильный скелет. Этот документ — о том, что
> осталось за пределами текущего рефакторинга, и как довести проект до
> настоящей цели: **«кинул папку → получил результат» с расширением на любые
> задачи (pose, LLM, VAE, diffusion) без изменения ядра**.

## 1. Что уже хорошо (не трогать)

- **Реестры + фасад + TaskSpec + entry-point плагины** — правильный каркас.
  Расширение декораторами (`register_model/loss/task`) работает и не нарушает OCP.
- **Сегментация и классификация** уже выражены как TaskSpec'и поверх ядра.
- **TrainConfig / from_config** — воспроизводимость есть.
- **Тесты** (registry/api/paths/config/plugins/tiling) — есть.

## 2. Remaining проблемы (честный аудит)

### 2.1 Фасад не единый: у задач разные объекты и разный API
`fml.train(task="segmentation")` → `LazyNet`, `task="classification"` →
`ClassificationNet`. У них **разные сигнатуры** `fit()` (разные дефолты и
логика сохранения), разные `predict_*` (`predict_image/predict_folder` vs
только `predict_folder`), нет общего контракта. Пользователь, пришедший с
одной задачи, второй раз учит API. Это противоречит главному принципу —
минимум кода и когнитивной нагрузки.

### 2.2 Дублирование тренировочного цикла
`ClassificationTrainer` (~50 строк) — второй рукописный цикл: эпохи, early
stopping, чекпоинт, лог. `ml/trainer/Trainer` — третий. Каждая новая задача
(pose, VAE, diffusion) создаст четвёртый, пятый… Копироваться будут всегда:
epoch loop, AMP, early stopping, checkpoint, seed, логирование. Это главный
кандидат на генеризацию.

### 2.3 Контракт фабрик моделей несогласован
- Сегментационные фабрики: `factory(classes: list, activation=None)`.
- Классификационные: `getattr(tvm, name)(num_classes=n)` — захак-посредством.
- Нет метаданных: **какая задача поддерживает модель, сколько каналов на
  входе, какой дефолтный размер входа, есть ли pretrained**.
- Итог: `fml.available("model")` показывает всё подряд — сегментационные
  модели «видны» задаче классификации и наоборот; ошибки всплывают поздно
  (на первом forward).

### 2.4 Базовая установка всё ещё тяжёлая
`fast_ml_tools/__init__.py` строкой 1 делает `from .lazy.lazy import LazyNet`,
а `lazy.py` в шапке импортирует torch, albumentations, smp (через trainer).
Заявленные extras `[seg]/[classify]/[tune]` — фикция: `pip install .` без них
уже тянет torch+optuna+pycocotools. Ленивые импорты в builder'ах обнуляются
этим реэкспортом.

### 2.5 TrainConfig привязан к LazyNet
`_CONFIG_FIELDS` — захардкоженный кортеж атрибутов LazyNet. Запуски
классификации не сериализуются вообще. Конфиг — не свойство задачи, а
свойство *объекта-обёртки*, и это ошибка уровня дизайна.

### 2.6 «Кинул папки» — не магия, а ручная декларация
Пользователь обязан знать формат данных и передать его в конкретные параметры
(`train_img_dirs`+`train_mask_dirs`+`mask_suffix` vs `train_dir` ImageFolder).
Настоящее «кинул папку» — когда библиотека **сама определяет формат и задачу**
по содержимому папки.

### 2.7 Мелочи, которые накапливаются
- `print` вместо logging в classification (модуль `logging/` есть, но не связан).
- Нет управления seed/детерминизма, нет AMP, нет resume из чекпоинта на уровне
  фасада (есть только внутри Trainer для сегментации).
- `TaskSpec` image-центричен (`predict_folder`, `image_size`): для LLM/VAE/
  diffusion эти поля бессмысленны — abstraction leak.

## 3. Целевая архитектура v2

```
fast_ml_tools/
├── __init__.py          # ТОЛЬКО фасад: registry, api, paths, plugins. БЕЗ torch.
├── registry.py          # + метаданные записей (task-теги, каналы, input_size)
├── api.py               # train()/predict()/from_config() — единый контракт
├── protocol.py          # FastModel: базовый класс fit()/predict()/save()/config
├── engine.py            # Engine: epoch loop, early stop, checkpoint, callbacks,
│                        #   seed, AMP — генерик для всех задач
├── config.py            # RunConfig: task+model+data+train_hparams+seed (общий)
├── data/                # autodetect: папка → DataSpec (формат + задача)
│   ├── autodetect.py
│   └── specs.py         # ImageFolderSpec, ImgMaskDirsSpec, ...
├── tasks/               # TaskSpec'и: segmentation, classification, pose, ...
├── inference.py         # SegmentationPredictor (как есть)
├── lazy/                # LazyNet — тонкая обёртка над Engine (сегментация)
└── ml/                  # датасеты, лоссы, метрики, аугментации, модели
```

### Ключевая идея 1 — единый контракт `FastModel`

Все задачи возвращают объект одного базового класса (или Protocol):

```python
class FastModel:
    config: RunConfig                 # всегда сериализуем
    def fit(self, save_dir="./runs/latest") -> RunResult: ...
    def predict(self, input, **kw): ...          # путь/папка/массив — по задаче
    def save(self, path): ...
    @classmethod
    def load(cls, path): ...
    def resume(self, checkpoint): ...            # единый resume
```

`fit()` всегда пишет в одну структуру артефактов:
`runs/<name>/{best.pth, run_config.json, train_log.json}` — пользователь
запоминает одно место вместо `./lazy_data/models/best_model.pth` vs
`best_classifier.pth`.

### Ключевая идея 2 — `Engine` вместо самописных циклов

```python
engine = Engine(model, train_loader, val_loader, optimizer, loss_fn,
                early_stopping=10, amp=True, seed=42,
                callbacks=[CheckpointCB(), LogCB()])
engine.fit(epochs=100)
```

Задача описывает только своё: как собрать батч, лосс, метрики, постобработку.
Классификация после этого — ~60 строк спецификации, pose/diffusion — столько
же, а не копия трейнера.

### Ключевая идея 3 — модель = декларация + метаданные

Вместо рукописных фабрик — декларативная регистрация:

```python
register_model("unet/efficientnet-b4", task="segmentation",
               factory="smp:Unet", encoder="efficientnet-b4",
               pretrained="imagenet")
register_model("resnet18", task="classification",
               factory="torchvision:resnet18", pretrained="IMAGENET1K_V1")
```

Реестр хранит метаданные (задача, каналы входа, дефолтный input_size),
`available("model", task="classification")` фильтрует, а несовместимая модель
отсекается **до** обучения с внятной ошибкой. Кастомная фабрика
(`@register_model`) продолжает работать как раньше — через полный контракт.

### Ключевая идея 4 — автоопределение данных: настоящее «кинул папку»

```python
net = fml.train("data/")        # библиотека сама смотрит на папку
net.fit()
```

`data/autodetect.py` сканирует структуру и выводит `DataSpec`:
- `root/<class>/*.jpg` → classification (ImageFolder);
- `imgs/ + masks/` (пары по имени/суффиксу) → segmentation;
- `*.jpg + *.json (COCO)` → детекция/pose (заготовка);
- манифест в папке → явная задача из манифеста.

Не угадалась — понятная ошибка с подсказкой поддерживаемых форматов. Явные
аргументы (`train_img_dirs=...`) остаются и переопределяют автоопределение.

### Ключевая идея 5 — лёгкое ядро

`__init__.py` не импортирует torch. Базовые зависимости: только `numpy`,
`tqdm`. Всё остальное — extras (`[seg]`, `[classify]`, `[tune]`, `[llm]`,
`[diffusion]`). Реэкспорт `LazyNet` из `__init__` убрать или сделать ленивым
через модульный `__getattr__` (PEP 562) для обратной совместимости.

## 4. Целевой UX

```python
import fast_ml_tools as fml

# 1) максимум магии: папка → результат
net = fml.train("data/"); net.fit()
fml.predict("runs/latest", "new_images/")

# 2) явный контроль
net = fml.train(task="segmentation", model="unet/efficientnet-b4",
                data={"imgs": "imgs/", "masks": "masks/"},
                epochs=50, amp=True, seed=7)
net.fit()

# 3) воспроизводимость — бесплатно
fml.from_config("runs/latest/run_config.json")   # конфиг пишет сам fit()

# 4) расширение — без ядра
@fml.register_model("my_vit_unet", task="segmentation")
def my_vit_unet(ctx): ...          # ctx: n_classes, in_channels, pretrained

register_task("pose")(TaskSpec(name="pose", default_model="hrnet_w32",
                               builder=build_pose))
```

## 5. План миграции (фазы; каждая — отдельный PR, обратная совместимость)

### Фаза A — `FastModel` + `RunConfig` ✅
- `protocol.py`: базовый класс с `fit()/predict()/save()/config/resume`.
- `RunConfig` — общий датакласс (task, model, data, train_hparams, seed);
  `LazyNet` и `ClassificationNet` наследуют и отдают его; единый механизм
  сериализации; классификация получает конфиг (сейчас нет).
- Единая структура артефактов `runs/<name>/` + дефолт `fit()` туда.

*Реализация:* `protocol.FastModel` (`config`/`save_config`/`_resolve`); общий
конфиг — `TrainConfig` + `from_params()` (отдельный `RunConfig` не вводился:
`TrainConfig` уже покрывает task+params и совместим с `fml.from_config`);
алиас `predict()` у обеих задач; автосохранение `run_config.json` рядом с
весами у классификации. Структура `runs/<name>/` — задел под фазу F.

### Фаза B — `Engine` ✅ (сегментационный `Trainer` — позже)
- Выделить генерик из `ClassificationTrainer` и `ml/trainer/Trainer`:
  epoch loop, early stopping, checkpoint/resume, AMP, seed, callbacks, logging.
- `ClassificationTrainer` → спецификация поверх Engine (первый потребитель).
- `Trainer` (сегментация) мигрирует позже, не блокируя остальные фазы.

*Реализация:* `engine.Engine` (epoch loop, early stopping, checkpoint/resume,
AMP через `GradScaler`/`autocast`, seed, логирование `EpochsLogger`, метрики
через `make_metric_updater`, `extra_stats_fn`); `ClassificationTrainer` —
композиция поверх Engine с сохранённым публичным API. Сегментационный
`ml/trainer/Trainer` не тронут (оптимизирован под тайлинг/сетапы — миграция
отдельным PR).

### Фаза C — метаданные моделей ✅
- `Registry` хранит metadata; декларативные smp/torchvision-модели через
  `register_model(..., task=..., factory=...)`; `available(kind, task=...)`.
- Единый контракт фабрики `factory(ctx)`; старые `factory(classes, activation)`
  обёртываются совместимым адаптером.

*Реализация:* `Registry.register(..., task=...)` + `get_metadata()` +
фильтр `available(kind, task=...)`; встроенные сущности регистрируются
ленивыми фабриками (`_lazy_builtin`); torchvision-модели классификации
помечены `task="classification"`. Контракт `factory(classes, activation)`
пока сохранён как есть (единый `factory(ctx)` — задел под фазу F).

### Фаза D — автоопределение данных ✅
- `data/autodetect.py` + `DataSpec`; `fml.train(data_dir)` без явных папок;
  тесты на фикстурах форматов.

*Реализация:* `data/autodetect.detect_data()` + `data/specs.DataSpec`;
форматы: ImageFolder, `imgs/`+`masks/`, маски суффиксом в корне, маски
в подпапке; `fml.train("data/")` и `fml.train(data="data/")`; явные
аргументы переопределяют автоопределение; тесты `tests/test_autodetect.py`.

### Фаза E — лёгкое ядро ✅
- `__init__.py` без torch; ленивый `__getattr__` для `LazyNet`;
  урезание base-dependencies в `pyproject.toml`; проверка «import работает
  без torch, torch-код падает только при обращении».

*Реализация:* `__init__.py` на PEP 562 (`_LAZY_ATTRS` + `__getattr__` с
кэшированием); torch/cv2 убраны из шапки `tasks/classification.py`;
base-зависимости = `numpy`+`tqdm`, extras `[seg]`/`[classify]` содержат
полный стек; проверка — `tests/test_light_import.py` (подпроцесс без torch).

### Фаза F — новые задачи-доказательства (по желанию)
- `pose` или `detection` как третья задача на Engine — проверка, что
  добавление задачи реально стоит <150 строк и не трогает ядро.
- Для LLM/VAE/diffusion: `FastModel.predict()` не привязан к изображениям —
  контракт это позволяет; image-специфичные поля живут в параметрах
  builder'ов, а не в `TaskSpec`.

## 6. Что сознательно НЕ делаем

- Не переписываем LazyNet целиком — он работает; рефакторинг инкрементальный.
- Не вводим YAML-конфиги «как в Lightning» — JSON + kwargs фасада достаточно
  и уже есть.
- Не тащим hydra/typer — ядро должно остаться лёгким.
- LLM/diffusion не форсим в «папки с картинками»: для них TaskSpec даёт
  только builder-контракт, данные и инференс — ответственность задачи.