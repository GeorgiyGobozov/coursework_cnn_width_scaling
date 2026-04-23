 
# models/resnet.py
"""Реализация ResNet-18 с поддержкой масштабирования ширины каналов."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict, Any

from .basic_block import BasicBlock


class ResNet(nn.Module):
    """
    ResNet архитектура с поддержкой масштабирования ширины.
    
    Поддерживает различную глубину через параметр num_blocks.
    """
    
    def __init__(
        self,
        block,
        num_blocks: List[int],
        num_classes: int = 100,
        channels: Optional[List[int]] = None
    ):
        """
        Args:
            block: Тип residual блока (BasicBlock или Bottleneck)
            num_blocks: Количество блоков в каждом слое [2, 2, 2, 2] для ResNet-18
            num_classes: Количество классов для классификации
            channels: Список каналов для каждого слоя [c1, c2, c3, c4]
        """
        super(ResNet, self).__init__()
        
        # Установка каналов (по умолчанию [64, 128, 256, 512])
        if channels is None:
            channels = [64, 128, 256, 512]
        
        self.in_planes = channels[0]
        self.channels = channels
        self.num_classes = num_classes
        
        # Начальный сверточный слой (вход 3x32x32 -> 64x32x32)
        self.conv1 = nn.Conv2d(
            3, channels[0], kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels[0])
        
        # Residual слои
        self.layer1 = self._make_layer(block, channels[0], num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, channels[1], num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, channels[2], num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, channels[3], num_blocks[3], stride=2)
        
        # Классификатор
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channels[3] * block.expansion, num_classes)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _make_layer(
        self,
        block,
        planes: int,
        num_blocks: int,
        stride: int
    ) -> nn.Sequential:
        """
        Создание слоя из нескольких residual блоков.
        
        Args:
            block: Тип блока
            planes: Количество каналов в блоке
            num_blocks: Количество блоков в слое
            stride: Шаг для первого блока (1 или 2)
        
        Returns:
            Sequential контейнер с блоками
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Инициализация весов Xavier/He."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        """
        Прямой проход.
        
        Args:
            x: Входной тензор [batch_size, 3, 32, 32]
            return_features: Возвращать ли промежуточные признаки
        
        Returns:
            Выходные логиты [batch_size, num_classes]
            или (логиты, словарь признаков) если return_features=True
        """
        features = {}
        
        # Начальный слой
        out = F.relu(self.bn1(self.conv1(x)))
        features['after_conv1'] = out
        
        # Residual слои
        out = self.layer1(out)
        features['layer1'] = out
        
        out = self.layer2(out)
        features['layer2'] = out
        
        out = self.layer3(out)
        features['layer3'] = out
        
        out = self.layer4(out)
        features['layer4'] = out
        
        # Классификатор
        out = self.avg_pool(out)
        features['after_avgpool'] = out
        
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        
        if return_features:
            return out, features
        return out
    
    def get_complexity_stats(self) -> Dict[str, Any]:
        """
        Получение статистики сложности модели.
        
        Returns:
            Словарь с количеством параметров и FLOPs
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'num_layers': len(list(self.modules())),
            'num_blocks': sum(len(layer) for layer in [self.layer1, self.layer2, self.layer3, self.layer4])
        }
    
    def get_channel_config(self) -> Dict[str, List[int]]:
        """
        Получение конфигурации каналов.
        
        Returns:
            Словарь с количеством каналов в каждом слое
        """
        return {
            'input_channels': 3,
            'conv1_channels': self.conv1.out_channels,
            'layer1_channels': self.channels[0],
            'layer2_channels': self.channels[1],
            'layer3_channels': self.channels[2],
            'layer4_channels': self.channels[3],
            'fc_input_size': self.fc.in_features,
            'fc_output_size': self.fc.out_features
        }


def create_scaled_resnet18(
    alpha: float,
    num_classes: int = 100,
    verbose: bool = False
) -> ResNet:
    """
    Создание масштабированной версии ResNet-18.
    
    Args:
        alpha: Коэффициент масштабирования (1.0, 0.75, 0.5, 0.25)
        num_classes: Количество классов
        verbose: Выводить информацию о модели
    
    Returns:
        Модель ResNet-18 с масштабированной шириной
    """
    base_channels = [64, 128, 256, 512]
    scaled_channels = [max(1, int(c * alpha)) for c in base_channels]
    
    if verbose:
        print(f"\nCreating ResNet-18 with alpha={alpha}")
        print(f"  Base channels: {base_channels}")
        print(f"  Scaled channels: {scaled_channels}")
    
    model = ResNet(
        block=BasicBlock,
        num_blocks=[2, 2, 2, 2],
        num_classes=num_classes,
        channels=scaled_channels
    )
    
    if verbose:
        stats = model.get_complexity_stats()
        print(f"  Total parameters: {stats['total_params'] / 1e6:.2f}M")
        print(f"  Trainable parameters: {stats['trainable_params'] / 1e6:.2f}M")
    
    return model


# Словарь для быстрого создания моделей
MODEL_REGISTRY = {
    'resnet18_alpha_1.0': lambda: create_scaled_resnet18(1.0),
    'resnet18_alpha_0.75': lambda: create_scaled_resnet18(0.75),
    'resnet18_alpha_0.5': lambda: create_scaled_resnet18(0.5),
    'resnet18_alpha_0.25': lambda: create_scaled_resnet18(0.25),
}


def get_model(model_name: str, num_classes: int = 100) -> ResNet:
    """
    Получение модели по имени.
    
    Args:
        model_name: Имя модели из MODEL_REGISTRY
        num_classes: Количество классов
    
    Returns:
        Модель
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(MODEL_REGISTRY.keys())}")
    
    model = MODEL_REGISTRY[model_name]()
    
    # Обновление классификатора если нужно другое количество классов
    if model.num_classes != num_classes:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        model.num_classes = num_classes
    
    return model