 
# visualization/results_plots.py
"""Визуализация результатов экспериментов."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def plot_accuracy_vs_flops(
    results_df: pd.DataFrame,
    save_path: Optional[str] = None,
    fig_size: Tuple[int, int] = (10, 6)
):
    """
    Построение графика зависимости Accuracy от FLOPs.
    
    Args:
        results_df: DataFrame с колонками 'alpha', 'best_acc', 'total_flops_g'
        save_path: Путь для сохранения
        fig_size: Размер фигуры
    """
    plt.figure(figsize=fig_size)
    
    # Сортировка по FLOPs
    results_df = results_df.sort_values('total_flops_g')
    
    # Построение графика
    plt.plot(results_df['total_flops_g'], results_df['best_acc'], 
             'o-', linewidth=2, markersize=10, color='blue', markerfacecolor='red')
    
    # Добавление подписей для каждой точки
    for idx, row in results_df.iterrows():
        plt.annotate(f"α={row['alpha']}\n{row['best_acc']:.1f}%", 
                    (row['total_flops_g'], row['best_acc']),
                    xytext=(5, 5), textcoords='offset points', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
    
    plt.xlabel('FLOPs (Giga)', fontsize=12)
    plt.ylabel('Top-1 Accuracy (%)', fontsize=12)
    plt.title('Accuracy vs Computational Cost Trade-off', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    # Добавление линии тренда
    z = np.polyfit(results_df['total_flops_g'], results_df['best_acc'], 2)
    p = np.poly1d(z)
    x_trend = np.linspace(results_df['total_flops_g'].min(), results_df['total_flops_g'].max(), 100)
    plt.plot(x_trend, p(x_trend), '--', color='gray', alpha=0.7, label='Quadratic fit')
    
    plt.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved accuracy vs FLOPs plot to {save_path}")
    
    plt.show()


def plot_parameter_efficiency(
    results_df: pd.DataFrame,
    save_path: Optional[str] = None
):
    """
    Построение графика эффективности использования параметров.
    
    Args:
        results_df: DataFrame с результатами
        save_path: Путь для сохранения
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Accuracy vs Parameters
    ax1.plot(results_df['total_params_m'], results_df['best_acc'], 
             'o-', linewidth=2, markersize=10, color='green')
    ax1.set_xlabel('Parameters (Millions)', fontsize=12)
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy vs Model Size', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    for idx, row in results_df.iterrows():
        ax1.annotate(f"α={row['alpha']}", 
                    (row['total_params_m'], row['best_acc']),
                    xytext=(3, 3), textcoords='offset points', fontsize=8)
    
    # Efficiency (Accuracy / FLOPs)
    efficiency = results_df['best_acc'] / results_df['total_flops_g']
    bars = ax2.bar([f"α={a}" for a in results_df['alpha']], efficiency, 
                   color='coral', edgecolor='black')
    ax2.set_xlabel('Model Configuration', fontsize=12)
    ax2.set_ylabel('Accuracy per GFLOP (%)', fontsize=12)
    ax2.set_title('Computational Efficiency', fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Добавление значений
    for bar, eff in zip(bars, efficiency):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{eff:.2f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Model Efficiency Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved efficiency plot to {save_path}")
    
    plt.show()


def create_results_table(
    results_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Создание форматированной таблицы результатов.
    
    Args:
        results_df: DataFrame с результатами
        save_path: Путь для сохранения (LaTeX или CSV)
    
    Returns:
        Форматированный DataFrame
    """
    # Форматирование таблицы
    table_df = results_df.copy()
    table_df['alpha'] = table_df['alpha'].apply(lambda x: f"{x:.2f}")
    table_df['best_acc'] = table_df['best_acc'].apply(lambda x: f"{x:.2f}%")
    table_df['total_flops_g'] = table_df['total_flops_g'].apply(lambda x: f"{x:.3f}")
    table_df['total_params_m'] = table_df['total_params_m'].apply(lambda x: f"{x:.2f}")
    
    if 'training_time' in table_df.columns:
        table_df['training_time'] = table_df['training_time'].apply(lambda x: f"{x:.0f}s")
    
    # Переименование колонок
    table_df.columns = ['Alpha', 'Best Acc', 'FLOPs (G)', 'Params (M)', 'Training Time']
    
    # Сохранение в CSV
    if save_path and save_path.endswith('.csv'):
        table_df.to_csv(save_path, index=False)
        logger.info(f"Saved results table to {save_path}")
    
    # Сохранение в LaTeX
    if save_path and save_path.endswith('.tex'):
        with open(save_path, 'w') as f:
            f.write(table_df.to_latex(index=False))
        logger.info(f"Saved LaTeX table to {save_path}")
    
    return table_df