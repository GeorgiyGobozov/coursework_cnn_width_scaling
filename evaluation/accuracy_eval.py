 
# evaluation/accuracy_eval.py
"""Оценка точности моделей."""

import torch
import numpy as np
from typing import Dict, Any, Tuple


def evaluate_accuracy(
    model: torch.nn.Module,
    dataloader,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Оценка точности модели на датасете.
    
    Args:
        model: Модель для оценки
        dataloader: DataLoader с данными
        device: Устройство
    
    Returns:
        Словарь с метриками
    """
    model = model.to(device)
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100.0 * correct / total
    
    return {
        'accuracy': accuracy,
        'correct': correct,
        'total': total
    }


def evaluate_per_class_accuracy(
    model: torch.nn.Module,
    dataloader,
    num_classes: int = 100,
    device: str = "cuda"
) -> np.ndarray:
    """
    Оценка точности по каждому классу.
    
    Returns:
        Массив accuracy для каждого класса
    """
    model = model.to(device)
    model.eval()
    
    correct_per_class = torch.zeros(num_classes)
    total_per_class = torch.zeros(num_classes)
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for label, pred in zip(labels, predicted):
                total_per_class[label] += 1
                if label == pred:
                    correct_per_class[label] += 1
    
    per_class_acc = (correct_per_class / total_per_class) * 100
    return per_class_acc.numpy()