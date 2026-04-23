 
# models/basic_block.py
"""Базовый Residual блок для ResNet."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    Базовый Residual блок для ResNet-18/34.
    
    Архитектура:
        Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> Add(shortcut) -> ReLU
    """
    expansion = 1  # Коэффициент расширения каналов
    
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        """
        Args:
            in_planes: Количество входных каналов
            planes: Количество выходных каналов
            stride: Шаг свертки (1 или 2 для downsampling)
        """
        super(BasicBlock, self).__init__()
        
        # Первый сверточный слой
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        
        # Второй сверточный слой
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(self.expansion * planes)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход через блок."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # Skip connection
        out = F.relu(out)
        return out
    
    def get_output_channels(self) -> int:
        """Получение количества выходных каналов."""
        return self.expansion * self.conv2.out_channels


class BasicBlockDebug(BasicBlock):
    """Версия BasicBlock с отладочным выводом размерностей."""
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        print(f"  Input shape: {x.shape}")
        out = F.relu(self.bn1(self.conv1(x)))
        print(f"  After conv1: {out.shape}")
        out = self.bn2(self.conv2(out))
        print(f"  After conv2: {out.shape}")
        shortcut = self.shortcut(x)
        print(f"  Shortcut shape: {shortcut.shape}")
        out += shortcut
        out = F.relu(out)
        print(f"  Output shape: {out.shape}")
        return out