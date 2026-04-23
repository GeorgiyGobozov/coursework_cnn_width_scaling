 
# evaluation/flops_calculator.py
"""Расчет вычислительной сложности моделей."""

import torch
import numpy as np
from typing import Dict, Any, List, Tuple
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_flops(
    model: torch.nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 32, 32),
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Вычисление FLOPs и количества параметров модели.
    
    Args:
        model: Модель для анализа
        input_size: Размер входного тензора (batch, channels, height, width)
        device: Устройство для вычислений
    
    Returns:
        Словарь с метриками сложности
    """
    model = model.to(device)
    model.eval()
    
    # Создание случайного входного тензора
    input_tensor = torch.randn(input_size).to(device)
    
    # Вычисление FLOPs
    flops_analyzer = FlopCountAnalysis(model, input_tensor)
    total_flops = flops_analyzer.total()
    
    # Вычисление количества параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Детальная разбивка по слоям
    flops_by_module = {}
    for module_name, module_flops in flops_analyzer.by_module().items():
        flops_by_module[module_name] = module_flops
    
    return {
        'total_flops': total_flops,
        'total_flops_g': total_flops / 1e9,  # в гигафлопсах
        'total_params': total_params,
        'total_params_m': total_params / 1e6,  # в миллионах
        'trainable_params': trainable_params,
        'trainable_params_m': trainable_params / 1e6,
        'flops_by_module': flops_by_module,
        'parameter_table': parameter_count_table(model)
    }


def compute_flops_for_alphas(
    model_creator_fn,
    alphas: List[float],
    input_size: Tuple[int, int, int, int] = (1, 3, 32, 32)
) -> List[Dict[str, Any]]:
    """
    Вычисление FLOPs для различных коэффициентов масштабирования.
    
    Args:
        model_creator_fn: Функция создания модели (принимает alpha)
        alphas: Список коэффициентов масштабирования
        input_size: Размер входного тензора
    
    Returns:
        Список словарей с результатами для каждого alpha
    """
    results = []
    
    for alpha in alphas:
        logger.info(f"Computing FLOPs for alpha={alpha}")
        model = model_creator_fn(alpha)
        stats = compute_flops(model, input_size)
        
        results.append({
            'alpha': alpha,
            **stats
        })
        
        logger.info(f"  FLOPs: {stats['total_flops_g']:.2f} G")
        logger.info(f"  Params: {stats['total_params_m']:.2f} M")
    
    return results


def compute_flops_breakdown(model: torch.nn.Module, input_size: Tuple = (1, 3, 32, 32)) -> Dict[str, float]:
    """
    Детальная разбивка FLOPs по типам слоев.
    
    Returns:
        Словарь с FLOPs для каждого типа слоя
    """
    device = next(model.parameters()).device
    input_tensor = torch.randn(input_size).to(device)
    
    flops_analyzer = FlopCountAnalysis(model, input_tensor)
    
    breakdown = {}
    
    # Классификация по типам слоев
    for module_name, flops in flops_analyzer.by_module().items():
        if 'conv' in module_name.lower():
            if 'conv1' in module_name:
                breakdown['conv_initial'] = breakdown.get('conv_initial', 0) + flops
            else:
                breakdown['conv_residual'] = breakdown.get('conv_residual', 0) + flops
        elif 'bn' in module_name.lower():
            breakdown['batch_norm'] = breakdown.get('batch_norm', 0) + flops
        elif 'fc' in module_name.lower() or 'linear' in module_name.lower():
            breakdown['fully_connected'] = breakdown.get('fully_connected', 0) + flops
        elif 'relu' in module_name.lower():
            breakdown['activation'] = breakdown.get('activation', 0) + flops
    
    # Преобразование в проценты
    total = sum(breakdown.values())
    breakdown_percent = {k: (v / total) * 100 for k, v in breakdown.items()}
    
    return breakdown_percent