 
# config.py
"""Конфигурационные параметры для экспериментов."""

from dataclasses import dataclass
from typing import Tuple, List, Dict, Any

@dataclass
class DataConfig:
    """Конфигурация данных."""
    dataset_name: str = "CIFAR100"
    data_root: str = "./data"
    num_classes: int = 100
    img_size: int = 32
    mean: Tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
    std: Tuple[float, float, float] = (0.2675, 0.2565, 0.2761)
    
    # Аугментации
    random_crop_padding: int = 4
    random_horizontal_flip_prob: float = 0.5


@dataclass
class ModelConfig:
    """Конфигурация модели."""
    base_channels: List[int] = None  # [64, 128, 256, 512]
    alpha_values: List[float] = None  # Коэффициенты масштабирования
    
    def __post_init__(self):
        if self.base_channels is None:
            self.base_channels = [64, 128, 256, 512]
        if self.alpha_values is None:
            self.alpha_values = [1.0, 0.75, 0.5, 0.25]


@dataclass
class TrainingConfig:
    """Конфигурация обучения."""
    batch_size: int = 128
    num_epochs: int = 15
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    
    # Scheduler
    scheduler_type: str = "cosine"  # "cosine" или "step"
    step_size: int = 30
    gamma: float = 0.1
    
    # Ранняя остановка
    early_stopping_patience: int = 10
    early_stopping_delta: float = 0.001
    
    # Логирование
    log_interval: int = 100  # шагов между логами
    save_best: bool = True
    save_checkpoint_epochs: int = 2
    
    # Устройство
    device: str = "cuda"  # "cuda" или "cpu"
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class EvaluationConfig:
    """Конфигурация оценки."""
    batch_size_inference: int = 256
    num_inference_runs: int = 100  # для замера времени
    warmup_runs: int = 10


@dataclass
class VisualizationConfig:
    """Конфигурация визуализации."""
    fig_size: Tuple[int, int] = (12, 8)
    dpi: int = 150
    save_format: str = "png"
    cmap: str = "viridis"


class Config:
    """Главный конфигурационный класс."""
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.evaluation = EvaluationConfig()
        self.viz = VisualizationConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """Преобразование в словарь для логирования."""
        return {
            "data": self.data.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "viz": self.viz.__dict__
        }
    
    def update_from_dict(self, config_dict: Dict[str, Any]):
        """Обновление конфигурации из словаря."""
        for key, value in config_dict.items():
            if hasattr(self, key):
                for subkey, subvalue in value.items():
                    if hasattr(getattr(self, key), subkey):
                        setattr(getattr(self, key), subkey, subvalue)


# Глобальный экземпляр конфигурации
config = Config()