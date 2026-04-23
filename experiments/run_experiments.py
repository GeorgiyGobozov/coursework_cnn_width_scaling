 
# experiments/run_experiments.py
"""Запуск всех экспериментов для курсовой работы."""

import os
import sys
import json
import logging
import argparse
from datetime import datetime

# Добавление корневой директории в path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import matplotlib.pyplot as plt

from config import config
from data.dataset import load_cifar100, analyze_class_balance, visualize_data_samples
from models.resnet import create_scaled_resnet18
from training.trainer import ModelTrainer
from evaluation.flops_calculator import compute_flops_for_alphas
from evaluation.inference_time import measure_inference_time
from visualization.filters_viz import visualize_filters_for_alphas
from visualization.gradcam import GradCAM
from visualization.learning_curves import plot_learning_curves_comparison
from visualization.results_plots import plot_accuracy_vs_flops, create_results_table

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_directories():
    """Создание необходимых директорий."""
    dirs = [
        "./data",
        "./logs",
        "./results",
        "./results/figures",
        "./results/tables",
        "./results/gradcam",
        "./checkpoints"
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        logger.info(f"Created directory: {d}")


def run_single_experiment(
    alpha: float,
    train_loader,
    val_loader,
    experiment_dir: str
) -> dict:
    """
    Запуск одного эксперимента для заданного alpha.
    
    Args:
        alpha: Коэффициент масштабирования
        train_loader: DataLoader для тренировки
        val_loader: DataLoader для валидации
        experiment_dir: Директория для сохранения результатов
    
    Returns:
        Словарь с результатами эксперимента
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Starting experiment for alpha={alpha}")
    logger.info(f"{'='*60}")
    
    # Создание модели
    model = create_scaled_resnet18(alpha, num_classes=config.data.num_classes, verbose=True)
    
    # Подготовка директории для логов
    log_dir = os.path.join(experiment_dir, f"alpha_{alpha}")
    os.makedirs(log_dir, exist_ok=True)
    
    # Обучение
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        log_dir=log_dir
    )
    
    results = trainer.train()
    
    # Добавление информации о модели
    results['alpha'] = alpha
    results['model_params'] = sum(p.numel() for p in model.parameters()) / 1e6
    
    # Сохранение результатов
    with open(os.path.join(log_dir, 'results.json'), 'w') as f:
        json.dump({k: v for k, v in results.items() if k != 'history'}, f, indent=2)
    
    return results


def run_all_experiments():
    """Запуск всех экспериментов с разными alpha."""
    
    # Настройка
    setup_directories()
    experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = f"./logs/experiment_{experiment_name}"
    os.makedirs(experiment_dir, exist_ok=True)
    
    # Сохранение конфигурации
    with open(os.path.join(experiment_dir, 'config.json'), 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    
    # Загрузка данных
    logger.info("Loading CIFAR-100 dataset...")
    train_loader, val_loader = load_cifar100()
    
    # EDA
    logger.info("Performing EDA...")
    analyze_class_balance()
    visualize_data_samples()
    
    # Запуск экспериментов
    all_results = []
    
    for alpha in config.model.alpha_values:
        try:
            results = run_single_experiment(alpha, train_loader, val_loader, experiment_dir)
            all_results.append(results)
            
            # Очистка кэша GPU
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            logger.error(f"Experiment for alpha={alpha} failed: {e}")
            continue
    
    # Сохранение сводных результатов
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(experiment_dir, 'all_results.csv'), index=False)
    
    # Вычисление FLOPs для всех моделей
    logger.info("\nComputing FLOPs for all models...")
    flops_results = compute_flops_for_alphas(
        create_scaled_resnet18,
        config.model.alpha_values
    )
    
    flops_df = pd.DataFrame(flops_results)
    flops_df.to_csv(os.path.join(experiment_dir, 'flops_results.csv'), index=False)
    
    # Объединение результатов
    final_results = pd.merge(
        results_df[['alpha', 'best_acc', 'training_time']],
        flops_df[['alpha', 'total_flops_g', 'total_params_m']],
        on='alpha'
    )
    
    logger.info("\n" + "="*60)
    logger.info("FINAL RESULTS:")
    logger.info("="*60)
    logger.info(final_results.to_string())
    
    # Построение графиков
    logger.info("\nGenerating visualizations...")
    
    # График Accuracy vs FLOPs
    plot_accuracy_vs_flops(
        final_results,
        save_path="./results/figures/accuracy_vs_flops.png"
    )
    
    # Графики обучения
    for alpha in config.model.alpha_values:
        history_path = f"./logs/experiment_{experiment_name}/alpha_{alpha}/training_history.json"
        if os.path.exists(history_path):
            with open(history_path, 'r') as f:
                history = json.load(f)
            plot_learning_curves_comparison(
                {alpha: history},
                save_path=f"./results/figures/learning_curves_alpha_{alpha}.png"
            )
    
    # Визуализация фильтров
    visualize_filters_for_alphas(
        create_scaled_resnet18,
        config.model.alpha_values,
        save_dir="./results/figures"
    )
    
    # Создание таблицы для отчета
    create_results_table(final_results, save_path="./results/tables/results_table.tex")
    
    logger.info(f"\nAll experiments completed! Results saved to {experiment_dir}")
    
    return final_results


def main():
    parser = argparse.ArgumentParser(description="Run CNN width scaling experiments")
    parser.add_argument('--alpha', type=float, help='Run single experiment for specific alpha')
    parser.add_argument('--skip_training', action='store_true', help='Skip training, only evaluate')
    args = parser.parse_args()
    
    if args.alpha:
        # Запуск одного эксперимента
        setup_directories()
        train_loader, val_loader = load_cifar100()
        run_single_experiment(args.alpha, train_loader, val_loader, "./logs/single")
    else:
        # Запуск всех экспериментов
        run_all_experiments()


if __name__ == "__main__":
    main()