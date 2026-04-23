 
# visualization/learning_curves.py
"""Визуализация кривых обучения."""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_learning_curves(
    history: Dict[str, List[float]],
    title: str = "Learning Curves",
    save_path: Optional[str] = None,
    fig_size: Tuple[int, int] = (12, 5)
):
    """
    Построение графиков функции потерь и точности.
    
    Args:
        history: Словарь с историями обучения
        title: Заголовок графика
        save_path: Путь для сохранения
        fig_size: Размер фигуры
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # График потерь
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # График точности
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved learning curves to {save_path}")
    
    plt.show()


def plot_learning_curves_comparison(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
    fig_size: Tuple[int, int] = (14, 6)
):
    """
    Сравнение кривых обучения для разных моделей.
    
    Args:
        histories: Словарь {название_модели: история_обучения}
        save_path: Путь для сохранения
        fig_size: Размер фигуры
    """
    colors = ['blue', 'green', 'orange', 'red', 'purple', 'brown']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
    
    for idx, (model_name, history) in enumerate(histories.items()):
        color = colors[idx % len(colors)]
        epochs = range(1, len(history['val_acc']) + 1)
        
        # График потерь
        ax1.plot(epochs, history['val_loss'], color=color, 
                label=f'{model_name} (val)', linewidth=2, linestyle='-')
        ax1.plot(epochs, history['train_loss'], color=color, 
                label=f'{model_name} (train)', linewidth=1, linestyle='--', alpha=0.5)
        
        # График точности
        ax2.plot(epochs, history['val_acc'], color=color, 
                label=f'{model_name}', linewidth=2)
    
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Validation Loss Comparison')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Validation Accuracy Comparison')
    ax2.legend(loc='lower right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Learning Curves Comparison Across Different Widths', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved comparison curves to {save_path}")
    
    plt.show()


def plot_training_metrics_grid(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None
):
    """
    Создание сетки графиков для всех моделей.
    
    Args:
        histories: Словарь {название_модели: история_обучения}
        save_path: Путь для сохранения
    """
    num_models = len(histories)
    fig, axes = plt.subplots(num_models, 2, figsize=(12, 4 * num_models))
    
    if num_models == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (model_name, history) in enumerate(histories.items()):
        epochs = range(1, len(history['val_acc']) + 1)
        
        # График потерь
        axes[idx, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
        axes[idx, 0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
        axes[idx, 0].set_xlabel('Epoch')
        axes[idx, 0].set_ylabel('Loss')
        axes[idx, 0].set_title(f'{model_name} - Loss')
        axes[idx, 0].legend()
        axes[idx, 0].grid(True, alpha=0.3)
        
        # График точности
        axes[idx, 1].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
        axes[idx, 1].plot(epochs, history['val_acc'], 'r-', label='Validation', linewidth=2)
        axes[idx, 1].set_xlabel('Epoch')
        axes[idx, 1].set_ylabel('Accuracy (%)')
        axes[idx, 1].set_title(f'{model_name} - Accuracy')
        axes[idx, 1].legend()
        axes[idx, 1].grid(True, alpha=0.3)
    
    plt.suptitle('Training Metrics for All Models', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved metrics grid to {save_path}")
    
    plt.show()


def plot_best_accuracy_comparison(
    best_accuracies: Dict[str, float],
    save_path: Optional[str] = None
):
    """
    Построение графика сравнения лучших точностей.
    
    Args:
        best_accuracies: Словарь {название_модели: лучшая_точность}
        save_path: Путь для сохранения
    """
    models = list(best_accuracies.keys())
    accuracies = list(best_accuracies.values())
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(models)))
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    
    # Добавление значений на столбцы
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.xlabel('Model Configuration (Alpha)', fontsize=12)
    plt.ylabel('Best Validation Accuracy (%)', fontsize=12)
    plt.title('Best Accuracy Comparison Across Different Widths', fontsize=14, fontweight='bold')
    plt.ylim(0, max(accuracies) + 5)
    plt.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved accuracy comparison to {save_path}")
    
    plt.show()