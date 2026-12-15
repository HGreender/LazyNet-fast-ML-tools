# fast-ml-tools

Набор инструментов для быстрой разработки ML-решений по принципу
**«кинул папки → выбрал задачу и модель → получил результат»**.

Расширяется новыми архитектурами (UNet, UNet++, ViT и др.) и задачами
(сегментация, классификация, …) **без правки ядра** — через реестры и фасад.

## Установка

```bash
pip install -e .            # базовая установка (весь стек)
pip install -e ".[seg]"     # только сегментация
pip install -e ".[classify]"# только классификация
pip install -e ".[tune]"    # + Optuna-тюнинг
```

Проверка установки: `fast-ml-check` (или `python -m fast_ml_tools.check`).

## Быстрый старт

### Сегментация

```python
import fast_ml_tools as fml

# обучение: папки с изображениями и масками
net = fml.train(task="segmentation",
                model="efficientnetb4_unet++",
                loss="dice_focal",
                train_img_dirs=["data/imgs"],
                train_mask_dirs=["data/masks"])
net.fit()                       # -> ./lazy_data/models/best_model.pth

# инференс одной строкой: от весов до результатов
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
fml.available("loss")          # функции потерь
fml.available("augmentation")  # пайплайны аугментаций
```

## Воспроизводимость запусков

Конфиг запуска сериализуется в JSON и восстанавливается одной строкой:

```python
net.fit(save_model_path="runs/best.pth")
net.save_config("runs/run_config.json")     # снимок параметров

# позже — восстановление того же запуска:
net2 = fml.from_config("runs/run_config.json", model_path="runs/best.pth")
```

## Расширение без правки ядра

### Своя модель / лосс / аугментация

```python
import fast_ml_tools as fml
import torch.nn as nn

@fml.register_model("my_vit_unet", aliases=["vit-unet"])
def my_vit_unet(classes, activation=None):
    n = len(classes) if isinstance(classes, (list, tuple)) else classes
    ...  # -> nn.Module
    return model

@fml.register_loss("my_loss")
def my_loss():
    return nn.MSELoss()

# теперь доступно: fml.train(model="my_vit_unet", loss="my_loss")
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
├── registry.py     # реестры моделей/лоссов/задач/аугментаций
├── api.py          # фасад: train/load/predict/from_config/available/register_*
├── tasks/          # TaskSpec + builder'ы (segmentation, classification)
├── inference.py    # SegmentationPredictor — единый пайплайн инференса
├── config.py       # TrainConfig — сериализуемый конфиг запуска
├── plugins.py      # discover_plugins() — entry points сторонних пакетов
├── lazy/           # LazyNet (сегментация), LazyNetOptuna
└── ml/             # trainer, datasets, losses, metrics, utils
```

## Обратная совместимость

Классы `LazyNet` и `LazyNetOptuna` и сигнатуры их методов инференса сохранены —
старый код продолжает работать без изменений. Реестры и фасад — надстройка.
