 
# training/trainer.py
"""Класс для обучения моделей."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import logging
import json
import os
from datetime import datetime
from typing import Dict, Any, Optional, Callable

from config import config
from training.metrics import AverageMeter, compute_accuracy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Класс для обучения и валидации моделей.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config_dict: Optional[Dict[str, Any]] = None,
        log_dir: str = "./logs"
    ):
        """
        Args:
            model: Модель для обучения
            train_loader: DataLoader для тренировки
            val_loader: DataLoader для валидации
            config_dict: Словарь с конфигурацией обучения
            log_dir: Директория для сохранения логов
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Загрузка конфигурации
        if config_dict is None:
            self.cfg = {
                'batch_size': config.training.batch_size,
                'num_epochs': config.training.num_epochs,
                'learning_rate': config.training.learning_rate,
                'momentum': config.training.momentum,
                'weight_decay': config.training.weight_decay,
                'scheduler_type': config.training.scheduler_type,
                'step_size': config.training.step_size,
                'gamma': config.training.gamma,
            }
        else:
            self.cfg = config_dict
        
        # Устройство
        self.device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # Функция потерь
        self.criterion = nn.CrossEntropyLoss()
        
        # Оптимизатор
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.cfg['learning_rate'],
            momentum=self.cfg['momentum'],
            weight_decay=self.cfg['weight_decay']
        )
        
        # Scheduler
        if self.cfg['scheduler_type'] == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer, 
                T_max=self.cfg['num_epochs']
            )
        else:  # step
            self.scheduler = StepLR(
                self.optimizer,
                step_size=self.cfg['step_size'],
                gamma=self.cfg['gamma']
            )
        
        # Логирование
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        logger.info(f"Trainer initialized on device: {self.device}")
        logger.info(f"Training config: {self.cfg}")
    
    def train_epoch(self) -> tuple:
        """
        Обучение одной эпохи.
        
        Returns:
            (average_loss, accuracy)
        """
        self.model.train()
        
        losses = AverageMeter()
        top1 = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Метрики
            acc = compute_accuracy(outputs, targets)
            losses.update(loss.item(), inputs.size(0))
            top1.update(acc, inputs.size(0))
            
            # Обновление прогресс бара
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'Acc': f'{top1.avg:.2f}%'
            })
            
            # Логирование
            if batch_idx % config.training.log_interval == 0:
                logger.debug(f"Batch {batch_idx}: Loss {losses.avg:.4f}, Acc {top1.avg:.2f}%")
        
        return losses.avg, top1.avg
    
    def validate(self) -> tuple:
        """
        Валидация модели.
        
        Returns:
            (average_loss, accuracy)
        """
        self.model.eval()
        
        losses = AverageMeter()
        top1 = AverageMeter()
        
        with torch.no_grad():
            for inputs, targets in tqdm(self.val_loader, desc="Validation", leave=False):
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                
                acc = compute_accuracy(outputs, targets)
                
                losses.update(loss.item(), inputs.size(0))
                top1.update(acc, inputs.size(0))
        
        return losses.avg, top1.avg
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        Сохранение чекпоинта модели.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'cfg': self.cfg
        }
        
        # Сохранение последнего чекпоинта
        torch.save(checkpoint, os.path.join(self.log_dir, 'last_checkpoint.pth'))
        
        # Сохранение лучшей модели
        if is_best:
            torch.save(checkpoint, os.path.join(self.log_dir, 'best_model.pth'))
            logger.info(f"Saved best model with accuracy: {self.best_val_acc:.2f}%")
        
        # Периодическое сохранение
        if epoch % config.training.save_checkpoint_epochs == 0:
            torch.save(checkpoint, os.path.join(self.log_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Загрузка чекпоинта.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        logger.info(f"Best validation accuracy: {self.best_val_acc:.2f}%")
        
        return checkpoint['epoch']
    
    def train(self) -> Dict[str, Any]:
        """
        Полный цикл обучения.
        
        Returns:
            Словарь с результатами обучения
        """
        logger.info("Starting training...")
        start_time = datetime.now()
        
        for epoch in range(1, self.cfg['num_epochs'] + 1):
            logger.info(f"\n{'='*50}")
            logger.info(f"Epoch {epoch}/{self.cfg['num_epochs']}")
            
            # Обучение
            train_loss, train_acc = self.train_epoch()
            
            # Валидация
            val_loss, val_acc = self.validate()
            
            # Обновление scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Сохранение истории
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Логирование
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            logger.info(f"Learning Rate: {current_lr:.6f}")
            
            # Сохранение лучшей модели
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
            
            self.save_checkpoint(epoch, is_best)
            
            # Ранняя остановка (опционально)
            if hasattr(self, 'early_stopping_counter'):
                if val_acc < self.best_val_acc - config.training.early_stopping_delta:
                    self.early_stopping_counter += 1
                    if self.early_stopping_counter >= config.training.early_stopping_patience:
                        logger.info(f"Early stopping triggered at epoch {epoch}")
                        break
                else:
                    self.early_stopping_counter = 0
        
        # Сохранение истории в JSON
        history_path = os.path.join(self.log_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            # Конвертация numpy/tensor в float
            serializable_history = {}
            for key, values in self.history.items():
                serializable_history[key] = [float(v) if hasattr(v, 'item') else v for v in values]
            json.dump(serializable_history, f, indent=2)
        
        training_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"\nTraining completed in {training_time:.2f} seconds")
        logger.info(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch}")
        
        return {
            'best_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'training_time': training_time,
            'history': self.history
        }