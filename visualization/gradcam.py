 
# visualization/gradcam.py
"""Реализация Grad-CAM для визуализации карт активации."""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    
    Позволяет визуализировать области изображения, наиболее важные для
    классификации конкретного класса.
    """
    
    def __init__(self, model: torch.nn.Module, target_layer_names: List[str]):
        """
        Args:
            model: Модель для анализа
            target_layer_names: Список имен целевых слоев
        """
        self.model = model
        self.model.eval()
        self.target_layer_names = target_layer_names
        
        self.gradients = {}
        self.activations = {}
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Регистрация forward и backward хуков для целевых слоев."""
        def forward_hook(name):
            def hook(module, input, output):
                self.activations[name] = output.detach()
            return hook
        
        def backward_hook(name):
            def hook(module, grad_input, grad_output):
                self.gradients[name] = grad_output[0].detach()
            return hook
        
        for name, module in self.model.named_modules():
            if any(target_name in name for target_name in self.target_layer_names):
                module.register_forward_hook(forward_hook(name))
                module.register_backward_hook(backward_hook(name))
                logger.debug(f"Registered hooks for layer: {name}")
    
    def _find_target_layer(self) -> str:
        """Поиск последнего сверточного слоя для Grad-CAM."""
        conv_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layers.append(name)
        
        if conv_layers:
            return conv_layers[-1]  # Последний сверточный слой
        return 'layer4'  # Fallback
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        target_layer: Optional[str] = None
    ) -> np.ndarray:
        """
        Генерация Grad-CAM карты для заданного входного тензора.
        
        Args:
            input_tensor: Входной тензор [1, C, H, W]
            target_class: Целевой класс (если None - используется предсказанный)
            target_layer: Целевой слой (если None - автоматический)
        
        Returns:
            Тепловая карта размером [H, W]
        """
        # Определение целевого слоя
        if target_layer is None:
            target_layer = self._find_target_layer()
            logger.info(f"Using target layer: {target_layer}")
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Определение целевого класса
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        logger.info(f"Target class: {target_class}, Confidence: {F.softmax(output, dim=1)[0, target_class].item():.4f}")
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass для целевого класса
        loss = output[0, target_class]
        loss.backward()
        
        # Получение активаций и градиентов
        activations = self.activations.get(target_layer)
        gradients = self.gradients.get(target_layer)
        
        if activations is None or gradients is None:
            raise ValueError(f"Could not find activations/gradients for layer {target_layer}")
        
        # Вычисление весов каналов (global average pooling градиентов)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        
        # Взвешенная сумма активаций
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # ReLU для положительных влияний
        
        # Нормализация
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def generate_overlay(
        self,
        image: np.ndarray,
        cam: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET
    ) -> np.ndarray:
        """
        Наложение тепловой карты на исходное изображение.
        
        Args:
            image: Исходное изображение [H, W, C] в формате RGB (0-255)
            cam: Тепловая карта [H, W] (0-1)
            alpha: Прозрачность тепловой карты
            colormap: Цветовая карта OpenCV
        
        Returns:
            Изображение с наложенной тепловой картой
        """
        # Преобразование тепловой карты в цветное изображение
        heatmap = np.uint8(255 * cam)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Наложение
        overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
        
        return overlay
    
    def generate_and_save(
        self,
        image_tensor: torch.Tensor,
        original_image: np.ndarray,
        save_path: str,
        target_class: Optional[int] = None
    ):
        """
        Генерация Grad-CAM визуализации и сохранение.
        
        Args:
            image_tensor: Нормализованный входной тензор
            original_image: Исходное изображение (0-255)
            save_path: Путь для сохранения
            target_class: Целевой класс
        """
        # Генерация CAM
        cam = self.generate(image_tensor, target_class)
        
        # Изменение размера до размера изображения
        h, w = original_image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Наложение
        overlay = self.generate_overlay(original_image, cam_resized)
        
        # Сохранение
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 3, 1)
        plt.imshow(original_image)
        plt.title("Original Image")
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(cam_resized, cmap='jet')
        plt.title("Grad-CAM Heatmap")
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(overlay)
        plt.title("Overlay")
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Saved Grad-CAM visualization to {save_path}")


def visualize_multiple_gradcams(
    model: torch.nn.Module,
    images: List[torch.Tensor],
    original_images: List[np.ndarray],
    class_names: List[str],
    predictions: List[int],
    save_dir: str
):
    """
    Визуализация Grad-CAM для нескольких изображений.
    
    Args:
        model: Модель
        images: Список нормализованных тензоров
        original_images: Список исходных изображений
        class_names: Список названий классов
        predictions: Список предсказанных классов
        save_dir: Директория для сохранения
    """
    gradcam = GradCAM(model, ['layer4', 'layer3'])
    
    for idx, (img_tensor, orig_img, pred_class) in enumerate(zip(images, original_images, predictions)):
        # Подготовка входного тензора
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Генерация визуализации
        save_path = f"{save_dir}/gradcam_sample_{idx}_pred_{class_names[pred_class]}.png"
        
        try:
            cam = gradcam.generate(img_tensor, pred_class)
            h, w = orig_img.shape[:2]
            cam_resized = cv2.resize(cam, (w, h))
            overlay = gradcam.generate_overlay(orig_img, cam_resized)
            
            # Сохранение
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            
            axes[0].imshow(orig_img)
            axes[0].set_title("Original")
            axes[0].axis('off')
            
            axes[1].imshow(cam_resized, cmap='jet')
            axes[1].set_title(f"Grad-CAM\nPred: {class_names[pred_class]}")
            axes[1].axis('off')
            
            axes[2].imshow(overlay)
            axes[2].set_title("Overlay")
            axes[2].axis('off')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logger.info(f"Saved Grad-CAM for sample {idx} to {save_path}")
            
        except Exception as e:
            logger.error(f"Failed to generate Grad-CAM for sample {idx}: {e}")