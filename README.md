# fast-ml-tools

Набор инструментов для быстрой разработки ML-решений по принципу
**«кинул папки → выбрал задачу и модель → получил результат»**.

Расширяется новыми архитектурами (UNet, UNet++, ViT и др.) и задачами
(сегментация, классификация, …) **без правки ядра** — через реестры и фасад.

## Установка

```bash
pip install -e .            # лёгкое ядро (numpy+tqdm): реестры, фасад, конфиги
pip install -e ".[seg]"     # + стек сегментации (torch, smp, albumentations, ...)
pip install -e ".[classify]"# + стек классификации (torch, torchvision, ...)
pip install -e ".[tune]"    # + Optuna-тюнинг
pip install -e ".[all]"     # всё сразу
```

### uv (рекомендуется для разработки)

```bash
uv sync --extra seg --group dev   # окружение + стек сегментации + pytest
uv run pytest                     # тесты без ручной активации venv
uv run fast-ml run data/          # CLI внутри проектного окружения
```

Лок-файл — `uv.lock` (обновить: `uv lock`). Dev-зависимости объявлены
в `[dependency-groups]` `pyproject.toml` (PEP 735).

`import fast_ml_tools` не тянет torch/cv2 — тяжёлые классы подгружаются
лениво при первом использовании, поэтому реестры и фасад доступны даже
без установленного ML-стека.

Проверка установки: `fast-ml-check` (или `python -m fast_ml_tools.check`).

## Быстрый старт

### «Кинул папку» — без ручного декларирования формата

```python
import fast_ml_tools as fml

# библиотека сама определяет задачу и параметры по структуре папки:
#   root/<class>/*.jpg          → classification (ImageFolder)
#   root/imgs/ + root/masks/    → segmentation
#   root/img.jpg + img_mask.jpg → segmentation (суффикс масок)
net = fml.train("data/")
net.fit()
```

### Одна строка: «кинул папку и ушёл»

```python
import fast_ml_tools as fml

# train → fit → predict(test_dir) одной командой; артефакты в runs/exp1/
result = fml.run("data/", name="exp1", test_dir="test/")
# {'model_path': ..., 'config_path': ..., 'metadata_path': ..., 'predictions': ...}
```

### Командная строка `fast-ml` — без кода вообще

```bash
fast-ml run data/ --name exp1 --test-dir test/   # train → fit → predict одной командой
fast-ml train data/                       # задача и формат определяются автоматически
fast-ml train data/ --task segmentation --model efficientnetb4_unet --epochs 10
fast-ml predict runs/best.pth new_images/ out/   # задача — из run_config.json рядом с весами
fast-ml list model --task classification  # что доступно
fast-ml info efficientnetb4_unet          # метаданные: task, in_channels, pretrained
```

### Сегментация

```python
import fast_ml_tools as fml

# обучение: папки с изображениями и масками
net = fml.train(task="segmentation",
                model="efficientnetb4_unet++",
                loss="dice_focal",
                train_img_dirs=["data/imgs"],
                train_mask_dirs=["data/masks"])
net.fit()                       # -> ./fml_data/models/best_model.pth (+ run_config.json)

# инференс одной строкой: задача и архитектура восстанавливаются из run_config.json,
# который fit() кладёт рядом с весами — task/model указывать не нужно:
fml.predict("best_model.pth", "new_images/", "out/")
```

### Классификация

```python
import fast_ml_tools as fml

# формат ImageFolder: data/<class_name>/*.jpg
clf = fml.train(task="classification",
                model="resnet18",
                train_dir="data",
                image_size=(224, 224),
                epochs=10)
clf.fit()

# предикт: одно изображение или папка (-> predictions.csv)
clf.predict_image(img_rgb, top_k=3)
clf.predict_folder("new_images/", output_dir="out/")
```

### Что вообще есть

```python
fml.available("task")          # ['classification', 'segmentation']
fml.available("model")         # зарегистрированные архитектуры
fml.available("model", task="classification")  # только модели под задачу
fml.available("loss")          # функции потерь
fml.available("augmentation")  # пайплайны аугментаций
fml.info("efficientnetb4_unet")  # {'task': 'segmentation', 'in_channels': 3, 'pretrained': 'imagenet', ...}
```

## Воспроизводимость запусков

`fit()` автоматически кладёт рядом с весами два файла:

- `run_config.json` — входные параметры запуска (воспроизводимость);
- `run_metadata.json` — итог обучения: timestamp, версии библиотеки/Python/torch,
  git-коммит, устройство, размеры датасетов, best loss, метрики, длительность.

Конфиг сериализуется в JSON и восстанавливается одной строкой:

```python
net.fit(save_model_path="runs/best.pth")   # рядом: run_config.json + run_metadata.json
net.save_config("runs/run_config.json")    # снимок параметров вручную

# позже — восстановление того же запуска:
net2 = fml.from_config("runs/run_config.json", model_path="runs/best.pth")
```

## Расширение без правки ядра

### Своя модель / лосс / аугментация

```python
import fast_ml_tools as fml
import torch.nn as nn

# 1) декоратор над фабрикой — новый контракт factory(ctx) с метаданными:
@fml.register_model("my_vit_unet", task="segmentation", in_channels=3, pretrained="imagenet")
def my_vit_unet(ctx: fml.ModelContext):
    ...  # ctx.n_classes, ctx.in_channels, ctx.pretrained -> nn.Module
    return model

# 2) декларативно, без кода-фабрики — ленивая строка "module:attr":
fml.register_model("unet/efficientnet-b4", task="segmentation",
                   factory="my_package.models:build_unet", in_channels=3)

# 3) legacy-фабрика factory(classes, activation) тоже поддерживается —
#    вызов адаптируется автоматически по сигнатуре.

@fml.register_loss("my_loss", task="segmentation")
def my_loss():
    return nn.MSELoss()

# метаданные task позволяют отсекать несовместимое ДО обучения:
fml.train(task="segmentation", model="resnet18")  # ValueError: модель для classification
```

### Своя задача

```python
from fast_ml_tools import register_task
from fast_ml_tools.tasks import TaskSpec

def build_pose(model=None, loss=None, **kwargs):
    return MyPoseNet(model_name=model, **kwargs)   # объект с fit()/predict_*()

register_task("pose")(TaskSpec(
    name="pose",
    default_model="hrnet_w32",
    default_loss="wingloss",
    builder=build_pose,
))
```

### Плагин для стороннего пакета

Объявите entry point группы `fast_ml_tools` в своём `pyproject.toml`:

```toml
[project.entry-points."fast_ml_tools"]
my_models = "my_package.models:register"
```

Функция `register()` вызывается автоматически при `import fast_ml_tools` —
модели/лоссы/задачи регистрируются без явного `register_*`.

## Архитектура

Подробности — в [`ARCHITECTURE.md`](ARCHITECTURE.md): реестры, `TaskSpec`,
фасад, `SegmentationPredictor`, `TrainConfig`, план миграции по фазам.

```
fast_ml_tools/
├── registry.py     # реестры (+ ModelContext, декларативные "module:attr"-фабрики, create/info)
├── api.py          # фасад: train/load/predict/from_config/available/info/register_*
├── cli.py          # fast-ml: train/predict/list/info (argparse, ленивый импорт)
├── protocol.py     # FastModel — единый контракт всех задач (config/save_config/predict)
├── engine.py       # Engine — ЕДИНЫЙ генерик-цикл (BatchHandler, callbacks, AMP, Optuna, resume)
├── data_module.py  # DataModule — единый контракт загрузки данных (Segmentation/Classification)
├── tasks/          # TaskSpec + builder'ы (segmentation: SegmentationNet, classification)
├── data/           # detect_data() — автоопределение формата данных по папке
├── inference.py    # SegmentationPredictor — единый пайплайн инференса
├── config.py       # TrainConfig — сериализуемый конфиг запуска
├── plugins.py      # discover_plugins() — entry points сторонних пакетов
└── ml/             # datasets, losses, metrics, augmentations, utils, models
```

## Обратная совместимость

Классы `SegmentationNet` и `SegmentationOptuna` и сигнатуры их методов инференса сохранены —
старый код продолжает работать без изменений. Реестры и фасад — надстройка.

Исторические alias'ы эпохи `LazyNet` **удалены**: `LazyNet` / `LazyNetOptuna`
(используйте `SegmentationNet` / `SegmentationOptuna`), `TrainConfig.from_lazy_net()`
(используйте `TrainConfig.from_net()`), shim-пакет `fast_ml_tools.lazy/`
(используйте `fast_ml_tools.tasks.segmentation` или корень `fast_ml_tools`).
Дефолтный каталог артефактов — `./fml_data/` (ранее `./lazy_data/`).

Внутренний `ml/trainer/Trainer` удалён: сегментация и классификация обучаются
на едином `Engine` (Optuna-прuning и resume из логов переехали в него как
`optuna_trial=` и `resume_from=`). Публичные сигнатуры `SegmentationNet.fit` /
`fit_with_optuna` не изменились.

Единственное видимое изменение: базовая установка (`pip install fast-ml-tools`)
теперь лёгкая — для обучения/инференса нужен соответствующий extras
(`[seg]`/`[classify]`). Код, работавший с полной установкой, не меняется.
