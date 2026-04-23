 
# training/metrics.py
"""Метрики для оценки моделей."""

import torch
import numpy as np
from typing import Tuple, List


class AverageMeter:
    """Вычисление и хранение среднего значения метрики."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def compute_accuracy(outputs: torch.Tensor, targets: torch.Tensor, topk: Tuple[int] = (1,)) -> float:
    """
    Вычисление accuracy (Top-1 или Top-5).
    
    Args:
        outputs: Выход модели [batch_size, num_classes]
        targets: Целевые метки [batch_size]
        topk: Кортеж с k для вычисления (1, 5)
    
    Returns:
        Top-1 accuracy в процентах
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)
        
        _, pred = outputs.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        
        return res[0]  # Возвращаем Top-1 accuracy


def compute_confusion_matrix(outputs: torch.Tensor, targets: torch.Tensor, num_classes: int) -> np.ndarray:
    """
    Вычисление матрицы ошибок.
    
    Args:
        outputs: Выход модели [batch_size, num_classes]
        targets: Целевые метки [batch_size]
        num_classes: Количество классов
    
    Returns:
        Матрица ошибок размером [num_classes, num_classes]
    """
    _, preds = torch.max(outputs, 1)
    cm = torch.zeros(num_classes, num_classes)
    for t, p in zip(targets.view(-1), preds.view(-1)):
        cm[t.long(), p.long()] += 1
    
    return cm.numpy()


def compute_per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    """
    Вычисление accuracy для каждого класса.
    
    Args:
        cm: Матрица ошибок
    
    Returns:
        Массив accuracy для каждого класса
    """
    per_class_acc = cm.diagonal() / (cm.sum(axis=1) + 1e-8)
    return per_class_acc * 100


def compute_top5_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Вычисление Top-5 accuracy.
    
    Args:
        outputs: Выход модели [batch_size, num_classes]
        targets: Целевые метки [batch_size]
    
    Returns:
        Top-5 accuracy в процентах
    """
    return compute_accuracy(outputs, targets, topk=(1, 5))