# Архитектура fast-ml-tools

## Суть проекта

«Кинул папки — выбрал задачу и модель — получил результат». Минимум кода
для пользователя, максимум возможностей для расширения: разные архитектуры
(UNet, UNet++, ViT/SegFormer и др.) и задачи (сегментация, классификация,
pose, VAE, diffusion, LLM).

## Текущее состояние (до рефакторинга)

**Сильные стороны:**
- Правильный UX-инстинкт: `LazyNet(model_name, loss_name, dirs) → fit() → predict_folder()`.
- Хорошая декомпозиция утилит: тайлинг, метрики, лоссы, аугментации, датасеты.
- Smoke-тест установки, Optuna-интеграция, экспорт в ONNX.

**Проблемы:**
1. `LazyNet` — God-объект (~1100 строк): в одном конструкторе создание модели,
   датасеты, лоадеры, оптимизатор, scheduler, трейнер, инференс, визуализация, ONNX.
2. Жёстко зашитые `MODEL_FACTORIES`/`LOSS_FACTORIES` в `lazy.py`: добавить
   модель = править ядро (нарушение OCP).
3. Задача «сегментация» проставлена эвристиками по коду: `Trainer` предполагает
   батч `(images, masks)`, `sigmoid`, `isinstance`-диспетчер метрик.
4. Тяжёлые зависимости в base-install: `import fast_ml_tools` тянет torch, smp,
   optuna, pycocotools, albumentations.
5. Дублирование: инференс-логика в `_predict_mask` / `predict_single` /
   `predict_folder`; `visualize_heatmap_contours` ≈ `visualize_folder_heatmaps`;
   `LazyNetOptuna` дублирует ~30 параметров конструктора `LazyNet`.
6. Конфиг не сериализуется — запуск нельзя сохранить/воспроизвести.

## Целевая архитектура

```
fast_ml_tools/
├── registry.py        # Registry: реестры моделей/лоссов/задач/аугментаций  [ЕСТЬ]
├── tasks/             # TaskSpec — описание задачи + builder                 [ЕСТЬ]
│   ├── base.py
│   ├── segmentation.py
│   └── classification.py   # новая задача (ImageFolder + torchvision)        [ЕСТЬ]
├── api.py             # фасад: train()/load()/predict()/from_config()/...    [ЕСТЬ]
├── inference.py       # SegmentationPredictor — единый пайплайн инференса    [ЕСТЬ]
├── config.py          # TrainConfig — сериализуемый конфиг запуска           [ЕСТЬ]
├── plugins.py         # discover_plugins() — entry points сторонних пакетов  [ЕСТЬ]
├── lazy/              # LazyNet — реализация задачи segmentation             [ЛЕГАСИ]
├── ml/                # trainer, datasets, losses, metrics, utils            [ЛЕГАСИ]
└── ...
```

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
   `LazyNet.save_config()` и `fml.from_config()` — воспроизводимость запусков.

## План миграции (по фазам)

### Фаза 1 — каркас реестров и фасада (ВЫПОЛНЕНО)
- `registry.py`, `tasks/`, `api.py`, декораторы `register_*`.
- `LazyNet` резолвит имена моделей/лоссов через реестры (fallback после
  legacy-словарей — полная обратная совместимость).
- Фасад `train()/load()/predict()/available()`.
- Тесты `tests/test_registry_api.py`.

### Фаза 2 — разгрузка LazyNet (ВЫПОЛНЕНО)
- Инференс вынесен в `SegmentationPredictor` (`inference.py`): единый путь
  preprocess → forward → postprocess. `predict_single`/`predict_folder`/
  `_predict_mask`/визуализации — тонкие обёртки-делегаты (сигнатуры сохранены).
- Дубли `visualize_heatmap_contours`/`visualize_folder_heatmaps` сведены к
  общему `SegmentationPredictor.draw_contours` + `visualize_path`/`visualize_folder`.
- `LazyNetOptuna`: принимает параметр `factory` (LazyNet-совместимая фабрика)
  вместо жёсткой привязки к `LazyNet`.
- `isinstance`-диспетчер метрик в `Trainer.validate()` заменён на адаптеры
  `make_metric_updater()` (специфика формата — в самих метриках).

### Фаза 3 — конфиг и воспроизводимость (ВЫПОЛНЕНО)
- Датакласс `TrainConfig` (`config.py`) с `save()`/`load()` (JSON) и `build()`.
- `LazyNet.save_config()` — снимок параметров запуска; `fml.from_config()` —
  восстановление объекта через фасад.

### Фаза 4 — новые задачи и лёгкие extras (ВЫПОЛНЕНО)
- `tasks/classification.py`: `ClassificationNet` + `ClassDirsDataset` +
  компактный `ClassificationTrainer` + torchvision-модели (resnet18/50,
  efficientnet_b0, mobilenet_v3_small). Регистрируется как задача `classification`.
- Task-specific extras в `pyproject.toml`: `[seg]`, `[classify]`, `[tune]`.
- Плагин-обнаружение через `importlib.metadata` entry points (`plugins.py`,
  группа `fast_ml_tools`): сторонние пакеты регистрируют модели/задачи
  автоматически при импорте.

## Обратная совместимость

`LazyNet` и `LazyNetOptuna` полностью рабочи как раньше; реестры и фасад —
надстройка. Legacy-словари `MODEL_FACTORIES`/`LOSS_FACTORIES` в `lazy.py`
**удалены** (фаза 2): их записи перенесены в реестры из `api.py`, которые
теперь — единственная точка правды для встроенных и кастомных имён.
`LazyNet` резолвит модели/лоссы только через `MODEL_REGISTRY`/`LOSS_REGISTRY`;
`LazyNetOptuna` по умолчанию берёт пространства поиска из тех же реестров.
Публичные имена `LazyNet`/`LazyNetOptuna` и сигнатуры их методов инференса
сохранены — старый код продолжает работать без изменений.