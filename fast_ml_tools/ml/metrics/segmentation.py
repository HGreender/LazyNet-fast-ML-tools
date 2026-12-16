"""Метрики сегментации: torchmetrics-обёртки и COCO mAP для бинарных масок.

SegmentationMAP — скалярный mAP вместо словаря COCO-метрик;
masks_to_coco_detection — конвертация масок в COCO-формат детекции;
get_segmentation_metrics — фабрика метрик по именам.
"""
import cv2
import numpy as np
import torch
from loguru import logger
from torchmetrics.classification import BinaryAUROC, BinaryJaccardIndex
from torchmetrics.detection import MeanAveragePrecision
from torchmetrics.segmentation import DiceScore


class SegmentationMAP(MeanAveragePrecision):
    """
    COCO segmentation mAP для бинарных масок сегментации.

    Наследник MeanAveragePrecision с фиксированным iou_type="segm",
    возвращает скаляр вместо полного словаря COCO-метрик:
        - result_key="map_50"  -> mAP@0.5
        - result_key="map"     -> mAP@0.5:0.95 (дефолт COCO, 10 порогов IoU)
    """

    def __init__(self, result_key: str = "map", metric_name: str | None = None, **kwargs):
        kwargs.setdefault("iou_type", "segm")
        super().__init__(**kwargs)
        self.result_key = result_key
        # Уникальное имя для логирования: две mAP-метрики имеют один класс,
        # иначе вторая перезаписывает первую в словаре результатов
        self.metric_name = metric_name or result_key

    def compute(self):
        """Возвращает скалярное значение mAP вместо словаря всех COCO-метрик."""
        result = super().compute()
        return result[self.result_key]


def masks_to_coco_detection(probs, masks, threshold: float = 0.5):
    """
    Конвертирует батч карт вероятностей и ground-truth масок в COCO-формат
    детекции для MeanAveragePrecision(iou_type="segm").

    Каждая связная компонента маски считается отдельным "объектом" (метка 0):
        - masks: булев тензор [N, H, W]
        - scores: средняя вероятность внутри компоненты (для предсказаний)
        - labels: тензор классов (нули — бинарная сегментация)

    Args:
        probs: тензор вероятностей [B, 1, H, W] или [B, H, W] (после sigmoid).
        masks: ground-truth маски [B, 1, H, W] или [B, H, W], значения {0, 1}.
        threshold: порог бинаризации предсказаний.

    Returns:
        tuple: (preds, targets) — списки словарей длины B для metric.update().
    """
    if probs.dim() == 4:
        probs = probs.squeeze(1)
    if masks.dim() == 4:
        masks = masks.squeeze(1)

    probs_np = probs.cpu().numpy()
    masks_np = masks.cpu().numpy()

    def _to_detection(binary_mask: np.ndarray, prob: np.ndarray | None = None) -> dict:
        num_labels, labels = cv2.connectedComponents(binary_mask, connectivity=8)
        h, w = binary_mask.shape
        if num_labels <= 1:  # нет ни одного объекта
            return {
                "masks": torch.zeros((0, h, w), dtype=torch.bool),
                "scores": torch.zeros((0,), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            }
        comps = np.stack([labels == i for i in range(1, num_labels)])
        if prob is not None:
            scores = torch.tensor(
                [float(prob[c].mean()) for c in comps], dtype=torch.float32
            )
        else:
            scores = torch.ones((comps.shape[0],), dtype=torch.float32)
        return {
            "masks": torch.from_numpy(comps).bool(),
            "scores": scores,
            "labels": torch.zeros((comps.shape[0],), dtype=torch.int64),
        }

    preds, targets = [], []
    for prob, mask in zip(probs_np, masks_np, strict=False):
        preds.append(_to_detection((prob >= threshold).astype(np.uint8), prob))
        targets.append(_to_detection((mask > 0).astype(np.uint8)))
    return preds, targets


def make_metric_updater(metric):
    """Возвращает функцию ``update(outputs, masks)`` с учётом специфики метрики.

    Заменяет isinstance-диспетчер в Trainer: каждая метрика сама знает,
    в каком формате ожидает предсказания и целевые значения.

    - DiceScore(input_format="index") — бинарные индексы [B, H, W];
    - BinaryAUROC — вероятности после sigmoid;
    - MeanAveragePrecision — COCO-формат (см. masks_to_coco_detection);
    - остальные метрики — стандартный update(outputs, masks).
    """
    from torchmetrics.classification import BinaryAUROC
    from torchmetrics.detection import MeanAveragePrecision
    from torchmetrics.segmentation import DiceScore

    if isinstance(metric, DiceScore):
        def update(outputs, masks):
            target = masks.long()
            if target.dim() == 4 and target.shape[1] == 1:
                target = target.squeeze(1)
            pred = (torch.sigmoid(outputs) > 0.5).long()
            if pred.dim() == 4 and pred.shape[1] == 1:
                pred = pred.squeeze(1)
            metric.update(pred, target)
    elif isinstance(metric, BinaryAUROC):
        def update(outputs, masks):
            probs = torch.sigmoid(outputs)
            metric.update(probs.squeeze(1), masks.squeeze(1).long())
    elif isinstance(metric, MeanAveragePrecision):
        def update(outputs, masks):
            coco_preds, coco_targets = masks_to_coco_detection(torch.sigmoid(outputs), masks)
            metric.update(coco_preds, coco_targets)
    else:
        def update(outputs, masks):
            metric.update(outputs, masks)
    return update


def get_segmentation_metrics(metric_names: list[str] | None = None):
    """
    Возвращает список метрик torchmetrics по именам.

    Args:
        metric_names: Список имен метрик. Поддерживаются: 'IoU', 'Dice', 'AUC',
                      'mAP' (COCO segmentation mAP@0.5),
                      'mAP0.5:0.95' (COCO segmentation mAP@0.5:0.95).
                      Если None, возвращает IoU, Dice и AUC.

    Returns:
        List[torchmetrics.Metric]: Список объектов метрик.
    """
    if metric_names is None:
        metric_names = ["IoU", "Dice", "AUC"]

    # Фабрики вместо готовых экземпляров: mAP-метрики конструируются
    # только при запросе (для них требуется установленный pycocotools)
    metrics_map = {
        # BinaryJaccardIndex - это то же самое, что и IoU для бинарного случая
        "IoU": lambda: BinaryJaccardIndex(threshold=0.5),
        # BinaryDice рассчитывает коэффициент Дайса
        "Dice": lambda: DiceScore(
            num_classes=2,          # Фон (0) и Объект (1)
            average="macro",        # Усреднение по классам (рекомендуется)
            input_format="index"    # Ожидает тензоры формы [B, C, H, W] или индексы
        ),
        # BinaryAUROC - площадь под ROC-кривой
        "AUC": lambda: BinaryAUROC(),
        # mAP@0.5: COCO segmentation mAP при единственном пороге IoU 0.5
        "mAP": lambda: SegmentationMAP(result_key="map_50", iou_thresholds=[0.5],
                                       metric_name="mAP@0.5"),
        # mAP@0.5:0.95: дефолт COCO — усреднение по 10 порогам IoU от 0.5 до 0.95
        "mAP0.5:0.95": lambda: SegmentationMAP(result_key="map",
                                               metric_name="mAP@0.5:0.95"),
    }

    selected_metrics = []
    for name in metric_names:
        if name in metrics_map:
            # Каждый вызов создает новый экземпляр со своим состоянием
            selected_metrics.append(metrics_map[name]())
        else:
            logger.warning(f"Метрика '{name}' не найдена. Доступны: {list(metrics_map.keys())}")

    return selected_metrics


