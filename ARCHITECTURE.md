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
│   └── segmentation.py
├── api.py             # фасад: train()/load()/predict()/available()/register_* [ЕСТЬ]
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

4. **Ленивые импорты / extras** (в планах): `pip install fast-ml-tools[seg]`,
   `[classify]`, `[llm]`; тяжёлые импорты — внутри builder'ов (уже так в
   `tasks/segmentation.py`).

5. **Сериализуемый конфиг** (в планах): `TrainConfig`/`DataConfig`-датаклассы
   с `save()`/`load()` (YAML/JSON) — воспроизводимость запусков.

## План миграции (по фазам)

### Фаза 1 — каркас реестров и фасада (ВЫПОЛНЕНО)
- `registry.py`, `tasks/`, `api.py`, декораторы `register_*`.
- `LazyNet` резолвит имена моделей/лоссов через реестры (fallback после
  legacy-словарей — полная обратная совместимость).
- Фасад `train()/load()/predict()/available()`.
- Тесты `tests/test_registry_api.py`.

### Фаза 2 — разгрузка LazyNet
- Вынести инференс в `SegmentationPredictor` (единый путь preprocess →
  forward → postprocess; `predict_single`/`predict_folder`/визуализации
  используют его же).
- Удалить дубли `visualize_heatmap_contours`/`visualize_folder_heatmaps`
  (один метод + флаг пакетности).
- `LazyNetOptuna`: принимать готовый `LazyNet`/фабрику вместо дублирования
  30 параметров.
- Заменить `isinstance`-диспетчер метрик в `Trainer.validate()` на стратегию
  задачи (`TaskSpec.metrics_adapter`).

### Фаза 3 — конфиг и воспроизводимость
- Датаклассы `TrainConfig`/`DataConfig` + `save()/load()`; `fml.train(config=...)`.
- Автосохранение конфига рядом с весами при `fit()`.

### Фаза 4 — новые задачи и лёгкие extras
- `tasks/classification.py`, `tasks/pose.py` и т.д. по образцу segmentation.
- Перенос тяжёлых зависимостей в optional-dependencies по задачам.
- Плагин-обнаружение через `importlib.metadata` entry points — сторонние
  пакеты смогут регистрировать модели/задачи без явного `register_*`.

## Обратная совместимость

`LazyNet` и `LazyNetOptuna` полностью рабочи как раньше; реестры и фасад —
надстройка. Legacy-словари `MODEL_FACTORIES`/`LOSS_FACTORIES` в `lazy.py`
остались источником для старых имён, реестры дублируют их как единую
точку расширения (в фазе 2 словари можно удалить, оставив только реестры).