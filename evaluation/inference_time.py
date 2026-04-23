 
# evaluation/inference_time.py
"""Замер времени инференса моделей."""

import torch
import time
import numpy as np
from typing import Dict, Any, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def measure_inference_time(
    model: torch.nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 32, 32),
    num_runs: int = 100,
    warmup_runs: int = 10,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Измерение времени инференса модели.
    
    Args:
        model: Модель для тестирования
        input_size: Размер входного тензора (batch, channels, height, width)
        num_runs: Количество измерений
        warmup_runs: Количество прогревочных запусков
        device: Устройство ("cuda" или "cpu")
    
    Returns:
        Словарь со статистикой времени инференса
    """
    model = model.to(device)
    model.eval()
    
    # Создание случайного входного тензора
    input_tensor = torch.randn(input_size).to(device)
    
    # Прогрев (warmup)
    logger.info(f"Warming up with {warmup_runs} runs...")
    for _ in range(warmup_runs):
        with torch.no_grad():
            _ = model(input_tensor)
    
    # Синхронизация CUDA для точных замеров
    if device == "cuda":
        torch.cuda.synchronize()
    
    # Измерение времени
    times = []
    logger.info(f"Measuring inference time over {num_runs} runs...")
    
    for _ in range(num_runs):
        start_time = time.time()
        
        with torch.no_grad():
            _ = model(input_tensor)
        
        if device == "cuda":
            torch.cuda.synchronize()
        
        end_time = time.time()
        times.append((end_time - start_time) * 1000)  # в миллисекундах
    
    # Статистика
    times = np.array(times)
    
    results = {
        'mean_time_ms': np.mean(times),
        'std_time_ms': np.std(times),
        'min_time_ms': np.min(times),
        'max_time_ms': np.max(times),
        'p95_time_ms': np.percentile(times, 95),
        'p99_time_ms': np.percentile(times, 99),
        'fps': 1000.0 / np.mean(times)  # Frames per second
    }
    
    logger.info(f"Mean inference time: {results['mean_time_ms']:.2f} ms")
    logger.info(f"FPS: {results['fps']:.1f}")
    
    return results


def measure_batch_inference_time(
    model: torch.nn.Module,
    batch_sizes: list = [1, 8, 16, 32, 64, 128],
    device: str = "cuda"
) -> Dict[int, Dict[str, float]]:
    """
    Измерение времени инференса для разных batch size.
    
    Args:
        model: Модель для тестирования
        batch_sizes: Список batch size для тестирования
        device: Устройство
    
    Returns:
        Словарь с результатами для каждого batch size
    """
    results = {}
    
    for batch_size in batch_sizes:
        logger.info(f"Testing batch size: {batch_size}")
        
        input_size = (batch_size, 3, 32, 32)
        
        # Для больших batch size уменьшаем количество измерений
        num_runs = 50 if batch_size <= 32 else 20
        
        stats = measure_inference_time(
            model, 
            input_size=input_size,
            num_runs=num_runs,
            device=device
        )
        
        results[batch_size] = stats
    
    return results


def compare_inference_times(
    models: Dict[str, torch.nn.Module],
    device: str = "cuda"
) -> Dict[str, Dict[str, float]]:
    """
    Сравнение времени инференса нескольких моделей.
    
    Args:
        models: Словарь {имя_модели: модель}
        device: Устройство
    
    Returns:
        Словарь с результатами для каждой модели
    """
    results = {}
    
    for name, model in models.items():
        logger.info(f"Measuring inference time for {name}")
        results[name] = measure_inference_time(model, device=device)
    
    return results