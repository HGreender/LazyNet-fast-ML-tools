# lazyvision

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
uv run lazyvision run data/          # CLI внутри проектного окружения
```

Лок-файл — `uv.lock` (обновить: `uv lock`). Dev-зависимости объявлены
в `[dependency-groups]` `pyproject.toml` (PEP 735).

`import lazyvision` не тянет torch/cv2 — тяжёлые классы подгружаются
лениво при первом использовании, поэтому реестры и фасад доступны даже
без установленного ML-стека.

Проверка установки: `lazyvision-check` (или `python -m lazyvision.check`).

## Быстрый старт

### «Кинул папку» — без ручного декларирования формата

```python
import lazyvision as lv

# библиотека сама определяет задачу и параметры по структуре папки:
#   root/<class>/*.jpg          → classification (ImageFolder)
#   root/imgs/ + root/masks/    → segmentation
#   root/img.jpg + img_mask.jpg → segmentation (суффикс масок)
#   root/annotations.json + root/images/ → segmentation (COCO)
net = lv.train("data/")
net.fit()
```

### Одна строка: «кинул папку и ушёл»

```python
import lazyvision as lv

# train → fit → predict(test_dir) одной командой; артефакты в runs/exp1/
result = lv.run("data/", name="exp1", test_dir="test/")
# {'model_path': ..., 'config_path': ..., 'metadata_path': ..., 'predictions': ...}
```

### Командная строка `lazyvision` — без кода вообще

```bash
lazyvision run data/ --name exp1 --test-dir test/   # train → fit → predict одной командой
lazyvision train data/                       # задача и формат определяются автоматически
lazyvision train data/ --task segmentation --model efficientnetb4_unet --epochs 10
lazyvision predict runs/best.pth new_images/ out/   # задача — из run_config.json рядом с весами
lazyvision list model --task classification  # что доступно
lazyvision info efficientnetb4_unet          # метаданные: task, in_channels, pretrained
```

### Сегментация

```python
import lazyvision as lv

# обучение: папки с изображениями и масками
net = lv.train(task="segmentation",
                model="efficientnetb4_unet++",
                loss="dice_focal",
                train_img_dirs=["data/imgs"],
                train_mask_dirs=["data/masks"])
net.fit()                       # -> ./fml_data/models/best_model.pth (+ run_config.json)

# инференс одной строкой: задача и архитектура восстанавливаются из run_config.json,
# который fit() кладёт рядом с весами — task/model указывать не нужно:
lv.predict("best_model.pth", "new_images/", "out/")
```

### COCO-аннотации

Формат COCO (экспорт Roboflow/CVAT/аннотационных инструментов) определяется
автоматически или задаётся явно — полигоны и RLE рендерятся в бинарные маски,
дальше запуск идентичен парам img/mask:

```python
#   data/
#   ├── _annotations.coco.json    # images + annotations + categories
#   └── images/*.jpg

net = lv.train(task="segmentation", model="efficientnetb4_unet",
               coco_ann_file="data/_annotations.coco.json")
net.fit()

# категории, попадающие в маску — имена или id (по умолчанию — все):
net = lv.train(task="segmentation", coco_ann_file="data/ann.json",
               coco_categories=["dot", 2])

# отрендеренные маски: data/coco_masks/<stem>_mask.png (coco_masks_dir=... — своё место);
# lv.run("data/") тоже сработает — COCO опознаётся автоматически
```

Аннотации-bbox-блоки без пиксельной сегментации пропускаются со счётчиком;
для декодирования RLE используется `pycocotools` (входит в `[seg]`).

### Классификация

```python
import lazyvision as lv

# формат ImageFolder: data/<class_name>/*.jpg
clf = lv.train(task="classification",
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
lv.available("task")          # ['classification', 'segmentation']
lv.available("model")         # зарегистрированные архитектуры
lv.available("model", task="classification")  # только модели под задачу
lv.available("loss")          # функции потерь
lv.available("augmentation")  # пайплайны аугментаций
lv.info("efficientnetb4_unet")  # {'task': 'segmentation', 'in_channels': 3, 'pretrained': 'imagenet', ...}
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
net2 = lv.from_config("runs/run_config.json", model_path="runs/best.pth")
```

## Расширение без правки ядра

### Своя модель / лосс / аугментация

```python
import lazyvision as lv
import torch.nn as nn

# 1) декоратор над фабрикой — новый контракт factory(ctx) с метаданными:
@lv.register_model("my_vit_unet", task="segmentation", in_channels=3, pretrained="imagenet")
def my_vit_unet(ctx: lv.ModelContext):
    ...  # ctx.n_classes, ctx.in_channels, ctx.pretrained -> nn.Module
    return model

# 2) декларативно, без кода-фабрики — ленивая строка "module:attr":
lv.register_model("unet/efficientnet-b4", task="segmentation",
                   factory="my_package.models:build_unet", in_channels=3)

# 3) legacy-фабрика factory(classes, activation) тоже поддерживается —
#    вызов адаптируется автоматически по сигнатуре.

@lv.register_loss("my_loss", task="segmentation")
def my_loss():
    return nn.MSELoss()

# метаданные task позволяют отсекать несовместимое ДО обучения:
lv.train(task="segmentation", model="resnet18")  # ValueError: модель для classification
```

### Своя задача

```python
from lazyvision import register_task
from lazyvision.tasks import TaskSpec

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

Объявите entry point группы `lazyvision` в своём `pyproject.toml`:

```toml
[project.entry-points."lazyvision"]
my_models = "my_package.models:register"
```

Функция `register()` вызывается автоматически при `import lazyvision` —
модели/лоссы/задачи регистрируются без явного `register_*`.

## Архитектура

Подробности — в [`ARCHITECTURE.md`](ARCHITECTURE.md): реестры, `TaskSpec`,
фасад, `SegmentationPredictor`, `TrainConfig`, план миграции по фазам.

```
lazyvision/
├── registry.py     # реестры (+ ModelContext, декларативные "module:attr"-фабрики, create/info)
├── api.py          # фасад: train/load/predict/from_config/available/info/register_*
├── cli.py          # lazyvision: train/predict/list/info (argparse, ленивый импорт)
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
(используйте `TrainConfig.from_net()`), shim-пакет `lazyvision.lazy/`
(используйте `lazyvision.tasks.segmentation` или корень `lazyvision`).
Дефолтный каталог артефактов — `./fml_data/` (ранее `./lazy_data/`).

Внутренний `ml/trainer/Trainer` удалён: сегментация и классификация обучаются
на едином `Engine` (Optuna-прuning и resume из логов переехали в него как
`optuna_trial=` и `resume_from=`). Публичные сигнатуры `SegmentationNet.fit` /
`fit_with_optuna` не изменились.

Единственное видимое изменение: базовая установка (`pip install lazyvision`)
теперь лёгкая — для обучения/инференса нужен соответствующий extras
(`[seg]`/`[classify]`). Код, работавший с полной установкой, не меняется.
