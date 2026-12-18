# Примеры

Запускаемые Jupyter-ноутбуки, демонстрирующие возможности `lazyvision`.
Все примеры выполняются на синтетических данных и готовы к запуску
сразу после установки библиотеки. Кроме ноутбуков, всё доступно из терминала
через CLI `lazyvision` (`train` / `predict` / `list` / `info` — см. 00_quickstart).

## Установка

```bash
pip install -e .              # из корня репозитория
# или с extras нужных задач:
pip install -e ".[seg,classify]"
```

Запустите Jupyter и откройте ноутбук:

```bash
jupyter lab      # или: jupyter notebook
```

> В примерах используется `device_id=-1` — «дефолтная видеокарта, если есть,
> иначе CPU». Для конкретной GPU укажите `device_id=0`.
>
> При выполнении ноутбуков создаются папки `demo_data/` (синтетические данные)
> и `demo_outputs/` (результаты) — их можно удалять.

## Ноутбуки

| #  | Ноутбук | О чём |
|----|---------|-------|
| 00 | [00_quickstart.ipynb](00_quickstart.ipynb) | Быстрый старт: реестры, `available()`/`info()`, минимальный цикл «папки → результат», магический `predict()`, CLI `lazyvision` |
| 01 | [01_segmentation.ipynb](01_segmentation.ipynb) | Полный цикл сегментации: обучение, логи, инференс (одиночное/image/папка), визуализация контуров активаций, обучение и инференс с тайлингом, чекпоинты, COCO: обучение по JSON-аннотациям, смешивание датасетов |
| 02 | [02_classification.ipynb](02_classification.ipynb) | Классификация: данные ImageFolder, обучение, `predict_image` / `predict_folder` → CSV |
| 03 | [03_reproducibility.ipynb](03_reproducibility.ipynb) | Воспроизводимость: `TrainConfig`, `save_config`, `from_config`, `fit(auto_save_config=True)` |
| 04 | [04_extending.ipynb](04_extending.ipynb) | Расширение: свои модели/лоссы/задачи через `@lv.register_*`, декларативная `factory=`-регистрация, `ModelContext`, плагины (entry points) |

## Legacy-ноутбуки

- `SegmentationNet_fit_inference.ipynb`, `checkpoint_using.ipynb` — примеры с прямым
  API `SegmentationNet(...)` (работают, но рекомендуется фасад `lv.train()`).
  Содержат пути-заглушки (`BASE_DIR = r'path_to_directory/'`) — перед запуском
  замените их на реальные папки с данными.
- `process_json_to_mask.ipynb` — обработка JSON-масок.