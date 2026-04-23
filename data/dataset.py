 
# data/dataset.py
"""Загрузка и предобработка набора данных CIFAR-100."""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, Dict, Any
import logging

from config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    Получение трансформаций для данных.
    
    Args:
        train: Флаг тренировочного режима
    
    Returns:
        Композиция трансформаций
    """
    if train:
        transform = transforms.Compose([
            transforms.RandomCrop(config.data.img_size, 
                                  padding=config.data.random_crop_padding),
            transforms.RandomHorizontalFlip(
                p=config.data.random_horizontal_flip_prob),
            transforms.ToTensor(),
            transforms.Normalize(config.data.mean, config.data.std)
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(config.data.mean, config.data.std)
        ])
    
    return transform


def load_cifar100(
    batch_size: int = None,
    num_workers: int = None,
    download: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Загрузка CIFAR-100 датасета.
    
    Args:
        batch_size: Размер батча (по умолчанию из config)
        num_workers: Количество воркеров
        download: Скачать датасет, если отсутствует
    
    Returns:
        train_loader, test_loader
    """
    batch_size = batch_size or config.training.batch_size
    num_workers = num_workers or config.training.num_workers
    
    # Загрузка тренировочных данных
    train_dataset = torchvision.datasets.CIFAR100(
        root=config.data.data_root,
        train=True,
        download=download,
        transform=get_transforms(train=True)
    )
    
    # Загрузка тестовых данных
    test_dataset = torchvision.datasets.CIFAR100(
        root=config.data.data_root,
        train=False,
        download=download,
        transform=get_transforms(train=False)
    )
    
    # Создание DataLoader'ов
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.training.pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.training.pin_memory
    )
    
    logger.info(f"Train dataset size: {len(train_dataset)}")
    logger.info(f"Test dataset size: {len(test_dataset)}")
    logger.info(f"Number of classes: {config.data.num_classes}")
    
    return train_loader, test_loader


def get_class_distribution() -> Dict[int, int]:
    """
    Получение распределения классов в датасете.
    
    Returns:
        Словарь {class_id: count}
    """
    dataset = torchvision.datasets.CIFAR100(
        root=config.data.data_root,
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )
    
    distribution = {}
    for _, label in dataset:
        distribution[label] = distribution.get(label, 0) + 1
    
    return distribution


def visualize_data_samples(num_samples: int = 25):
    """
    Визуализация случайных образцов из датасета.
    
    Args:
        num_samples: Количество образцов для визуализации
    """
    dataset = torchvision.datasets.CIFAR100(
        root=config.data.data_root,
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )
    
    class_names = dataset.classes
    
    fig, axes = plt.subplots(5, 5, figsize=(12, 12))
    axes = axes.ravel()
    
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    for idx, ax in enumerate(axes):
        image, label = dataset[indices[idx]]
        # Денормализация для визуализации
        image = image * torch.tensor(config.data.std).view(3, 1, 1) + \
                torch.tensor(config.data.mean).view(3, 1, 1)
        image = image.clamp(0, 1)
        
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.set_title(class_names[label], fontsize=8)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/figures/data_samples.png', dpi=150, bbox_inches='tight')
    plt.show()


def analyze_class_balance():
    """
    Анализ баланса классов в датасете.
    """
    distribution = get_class_distribution()
    
    counts = list(distribution.values())
    min_count = min(counts)
    max_count = max(counts)
    mean_count = np.mean(counts)
    std_count = np.std(counts)
    
    logger.info(f"Class distribution analysis:")
    logger.info(f"  Min samples per class: {min_count}")
    logger.info(f"  Max samples per class: {max_count}")
    logger.info(f"  Mean samples per class: {mean_count:.2f}")
    logger.info(f"  Std samples per class: {std_count:.2f}")
    
    # Визуализация распределения
    plt.figure(figsize=(15, 6))
    plt.bar(distribution.keys(), distribution.values())
    plt.xlabel('Class ID')
    plt.ylabel('Number of samples')
    plt.title('Class Distribution in CIFAR-100')
    plt.axhline(y=mean_count, color='r', linestyle='--', label=f'Mean: {mean_count:.0f}')
    plt.legend()
    plt.savefig('results/figures/class_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Вывод о балансе
    if max_count - min_count <= 100:
        logger.info("Dataset is perfectly balanced")
    else:
        logger.warning("Dataset has class imbalance")
    
    return distribution