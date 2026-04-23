 
# visualization/filters_viz.py
"""Визуализация фильтров первого сверточного слоя."""

import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def visualize_filters(
    model: torch.nn.Module,
    layer_name: str = 'conv1',
    num_filters: int = 64,
    save_path: Optional[str] = None,
    fig_size: Tuple[int, int] = (12, 8)
):
    """
    Визуализация фильтров указанного сверточного слоя.
    
    Args:
        model: Модель
        layer_name: Имя слоя для визуализации
        num_filters: Количество фильтров для отображения
        save_path: Путь для сохранения
        fig_size: Размер фигуры
    """
    # Поиск слоя
    target_layer = None
    for name, module in model.named_modules():
        if layer_name in name and isinstance(module, torch.nn.Conv2d):
            target_layer = module
            break
    
    if target_layer is None:
        logger.warning(f"Layer {layer_name} not found, using first Conv2d layer")
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module
                break
    
    # Получение весов фильтров
    weights = target_layer.weight.data.cpu().numpy()
    # weights shape: [out_channels, in_channels, kernel_size, kernel_size]
    
    out_channels, in_channels, k_size, _ = weights.shape
    
    # Ограничение количества отображаемых фильтров
    num_filters = min(num_filters, out_channels)
    
    # Для цветных изображений (in_channels = 3) показываем RGB
    if in_channels == 3:
        # Нормализация весов для визуализации
        filters_to_show = weights[:num_filters].transpose(0, 2, 3, 1)
        
        # Нормализация каждого фильтра
        for i in range(num_filters):
            f_min, f_max = filters_to_show[i].min(), filters_to_show[i].max()
            if f_max - f_min > 1e-8:
                filters_to_show[i] = (filters_to_show[i] - f_min) / (f_max - f_min)
            filters_to_show[i] = np.clip(filters_to_show[i], 0, 1)
    
    else:
        # Для grayscale (in_channels = 1) или других
        filters_to_show = weights[:num_filters, 0]  # Берем первый входной канал
        
        # Нормализация
        for i in range(num_filters):
            f_min, f_max = filters_to_show[i].min(), filters_to_show[i].max()
            if f_max - f_min > 1e-8:
                filters_to_show[i] = (filters_to_show[i] - f_min) / (f_max - f_min)
    
    # Визуализация
    cols = int(np.ceil(np.sqrt(num_filters)))
    rows = int(np.ceil(num_filters / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=fig_size)
    axes = axes.ravel() if rows > 1 else [axes] if cols == 1 else axes.ravel()
    
    for i in range(num_filters):
        if in_channels == 3:
            axes[i].imshow(filters_to_show[i])
        else:
            axes[i].imshow(filters_to_show[i], cmap='gray')
        axes[i].set_title(f'Filter {i+1}', fontsize=8)
        axes[i].axis('off')
    
    # Скрыть лишние подграфики
    for i in range(num_filters, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'First Layer Filters ({layer_name})\nShape: {weights.shape}', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved filters visualization to {save_path}")
    
    plt.show()


def visualize_filters_for_alphas(
    model_creator_fn,
    alphas: list,
    save_dir: str = "./results/figures"
):
    """
    Визуализация фильтров для всех коэффициентов масштабирования.
    
    Args:
        model_creator_fn: Функция создания модели (принимает alpha)
        alphas: Список коэффициентов масштабирования
        save_dir: Директория для сохранения
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    for alpha in alphas:
        logger.info(f"Visualizing filters for alpha={alpha}")
        model = model_creator_fn(alpha)
        save_path = f"{save_dir}/filters_alpha_{alpha}.png"
        visualize_filters(model, save_path=save_path)