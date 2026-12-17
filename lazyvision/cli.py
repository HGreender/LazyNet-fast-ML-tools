"""Консольная команда ``lazyvision``: «кинул папку — получил результат» без кода.

Лёгкая: ``lazyvision`` импортируется лениво внутри команд, поэтому
``lazyvision --help`` и ``lazyvision list`` не тянут тяжёлый стек.

Пример::

    lazyvision train data/                              # задача и формат — авто
    lazyvision train data/ --task segmentation --model efficientnetb4_unet --epochs 10
    lazyvision predict runs/latest/best.pth new_images/ out/   # задача — из run_config.json
    lazyvision list model --task classification
    lazyvision info efficientnetb4_unet
"""
from __future__ import annotations

import argparse
import sys


def _parse_image_size(value: str | None):
    """'512x512' -> (512, 512)."""
    if not value:
        return None
    h, _, w = value.partition("x")
    return (int(h), int(w or h))


def _cmd_train(args) -> int:
    import lazyvision as lv

    kwargs: dict = {}
    if args.task:
        kwargs["task"] = args.task
    if args.model:
        kwargs["model"] = args.model
    if args.loss:
        kwargs["loss"] = args.loss
    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    if args.batch_size is not None:
        kwargs["batch_size"] = args.batch_size
    if args.device is not None:
        kwargs["device_id"] = args.device
    image_size = _parse_image_size(args.image_size)
    if image_size is not None:
        kwargs["image_size"] = image_size

    # data — именованным: первый позиционный параметр train() — task,
    # и позиционная передача + kwargs["task"] давали TypeError
    net = lv.train(data=args.data, **kwargs)
    net.fit()
    print(f"Готово. Веса: {getattr(net, 'model_path', '(сохранены)')}")
    return 0


def _cmd_predict(args) -> int:
    import lazyvision as lv

    lv.predict(args.weights, args.input_dir, args.output_dir)
    print(f"Результаты в {args.output_dir}")
    return 0


def _cmd_run(args) -> int:
    """Одна команда «кинул папку и ушёл»: train → fit → (опц.) predict."""
    import lazyvision as lv

    kwargs: dict = {}
    if args.task:
        kwargs["task"] = args.task
    if args.model:
        kwargs["model"] = args.model
    if args.loss:
        kwargs["loss"] = args.loss
    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    if args.batch_size is not None:
        kwargs["batch_size"] = args.batch_size
    if args.device is not None:
        kwargs["device_id"] = args.device
    image_size = _parse_image_size(args.image_size)
    if image_size is not None:
        kwargs["image_size"] = image_size

    result = lv.run(args.data, name=args.name, test_dir=args.test_dir, **kwargs)
    print(f"Готово. Веса: {result.get('model_path', '(сохранены)')}")
    if result.get("config_path"):
        print(f"Конфиг запуска: {result['config_path']}")
    if result.get("predictions"):
        print(f"Предсказания: {result['predictions']}")
    return 0


def _cmd_list(args) -> int:
    import lazyvision as lv

    for name in lv.available(args.kind, task=args.task):
        print(name)
    return 0


def _cmd_info(args) -> int:
    import lazyvision as lv

    for key, value in lv.info(args.name, kind=args.kind).items():
        print(f"{key:>14}: {value}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lazyvision",
        description="Ленивый ML: кинул папку с данными — получил обученную модель и инференс.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="обучить модель на папке с данными")
    p_train.add_argument("data", help="путь к папке с данными (формат и задача определяются автоматически)")
    p_train.add_argument("--task", help="имя задачи (segmentation, classification, ...)")
    p_train.add_argument("--model", help="имя модели из реестра")
    p_train.add_argument("--loss", help="имя лосса из реестра")
    p_train.add_argument("--epochs", type=int, help="число эпох")
    p_train.add_argument("--batch-size", dest="batch_size", type=int, help="размер батча")
    p_train.add_argument("--image-size", dest="image_size", help="размер входа 'HxW', например 512x512")
    p_train.add_argument("--device", type=int,
                         help="device_id (по умолчанию 0; -1 — дефолтная видеокарта, "
                              "если есть, иначе CPU)")
    p_train.set_defaults(func=_cmd_train)

    p_run = sub.add_parser("run", help="одна команда: train → fit → (опц.) predict")
    p_run.add_argument("data", help="путь к папке с данными (формат и задача определяются автоматически)")
    p_run.add_argument("--task", help="имя задачи (segmentation, classification, ...)")
    p_run.add_argument("--model", help="имя модели из реестра")
    p_run.add_argument("--loss", help="имя лосса из реестра")
    p_run.add_argument("--name", help="имя запуска: артефакты в runs/<name>/")
    p_run.add_argument("--test-dir", dest="test_dir", help="папка для инференса после обучения")
    p_run.add_argument("--epochs", type=int, help="число эпох")
    p_run.add_argument("--batch-size", dest="batch_size", type=int, help="размер батча")
    p_run.add_argument("--image-size", dest="image_size", help="размер входа 'HxW', например 512x512")
    p_run.add_argument("--device", type=int,
                         help="device_id (по умолчанию 0; -1 — дефолтная видеокарта, "
                              "если есть, иначе CPU)")
    p_run.set_defaults(func=_cmd_run)

    p_predict = sub.add_parser("predict", help="инференс папки (задача восстанавливается из run_config.json)")
    p_predict.add_argument("weights", help="путь к .pth с весами")
    p_predict.add_argument("input_dir", help="папка с изображениями")
    p_predict.add_argument("output_dir", nargs="?", default="./fml_data/predictions/",
                           help="папка для результатов")
    p_predict.set_defaults(func=_cmd_predict)

    p_list = sub.add_parser("list", help="список зарегистрированных сущностей")
    p_list.add_argument("kind", nargs="?", default="model",
                        choices=["model", "loss", "task", "augmentation"])
    p_list.add_argument("--task", help="фильтр по задаче")
    p_list.set_defaults(func=_cmd_list)

    p_info = sub.add_parser("info", help="подробности о записи реестра")
    p_info.add_argument("name", help="имя сущности")
    p_info.add_argument("--kind", default="model",
                        choices=["model", "loss", "task", "augmentation"])
    p_info.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа команды ``lazyvision``."""
    args = build_parser().parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
