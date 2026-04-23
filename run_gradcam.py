# run_gradcam.py
"""Скрипт для генерации Grad-CAM визуализаций для CIFAR-100."""

import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import cv2

from models.resnet import create_scaled_resnet18
from visualization.gradcam import GradCAM

# Константы для CIFAR-100
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_cifar100_classes():
    """Возвращает список из 100 названий классов CIFAR-100."""
    return [
        'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
        'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
        'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
        'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
        'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
        'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
        'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
        'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
        'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
        'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
        'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
        'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
        'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
        'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
    ]


CIFAR100_CLASSES = get_cifar100_classes()


def denormalize(tensor):
    """Денормализация тензора для визуализации."""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, CIFAR100_MEAN, CIFAR100_STD):
        t.mul_(s).add_(m)
    tensor = torch.clamp(tensor, 0, 1)
    return tensor


def find_latest_experiment_dir():
    """Поиск последней папки с экспериментом."""
    log_dirs = glob.glob("./logs/experiment_*")
    if log_dirs:
        return max(log_dirs, key=os.path.getctime)
    return None


def load_model(alpha, model_path=None):
    """
    Загрузка обученной модели для CIFAR-100.
    """
    print(f"Loading model with alpha={alpha}")
    model = create_scaled_resnet18(alpha, num_classes=100)
    
    if model_path is None:
        latest_exp = find_latest_experiment_dir()
        if latest_exp:
            model_path = os.path.join(latest_exp, f"alpha_{alpha}", "best_model.pth")
            print(f"  Auto-detected: {model_path}")
        else:
            model_path = f"./logs/alpha_{alpha}/best_model.pth"
            print(f"  Using fallback: {model_path}")
    
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  ✓ Loaded checkpoint from {model_path}")
            print(f"    Best accuracy: {checkpoint.get('best_val_acc', 'N/A')}%")
            print(f"    Epoch: {checkpoint.get('epoch', 'N/A')}")
        else:
            model.load_state_dict(checkpoint)
            print(f"  ✓ Loaded weights from {model_path}")
    else:
        print(f"  ✗ Warning: {model_path} not found, using random weights")
    
    model.eval()
    return model


def get_test_images(num_images=6):
    """
    Загрузка тестовых изображений из CIFAR-100.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
    ])
    
    testset = torchvision.datasets.CIFAR100(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    # Выбор разнообразных изображений (разные классы)
    indices = []
    classes_found = set()
    
    for i in range(len(testset)):
        if len(indices) >= num_images:
            break
        label = testset[i][1]
        if label not in classes_found:
            indices.append(i)
            classes_found.add(label)
    
    while len(indices) < num_images:
        idx = np.random.randint(len(testset))
        if idx not in indices:
            indices.append(idx)
    
    images_tensor = []
    original_images = []
    labels = []
    
    for idx in indices:
        img_tensor, label = testset[idx]
        
        img_denorm = denormalize(img_tensor)
        img_np = img_denorm.permute(1, 2, 0).numpy()
        img_np = (img_np * 255).astype(np.uint8)
        
        images_tensor.append(img_tensor)
        original_images.append(img_np)
        labels.append(label)
    
    return images_tensor, original_images, labels, indices


def run_gradcam_for_alpha(alpha, images_tensor, original_images, labels, save_dir):
    """Запуск Grad-CAM для одной модели."""
    print(f"\n{'='*50}")
    print(f"Generating Grad-CAM for alpha={alpha}")
    print(f"{'='*50}")
    
    model = load_model(alpha)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    print(f"  Using device: {device}")
    
    gradcam = GradCAM(model, target_layer_names=['layer4', 'layer3'])
    
    alpha_dir = os.path.join(save_dir, f"alpha_{alpha}")
    os.makedirs(alpha_dir, exist_ok=True)
    
    for idx, (img_tensor, orig_img, true_label) in enumerate(zip(images_tensor, original_images, labels)):
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            pred_class = output.argmax(dim=1).item()
            confidence = torch.softmax(output, dim=1)[0, pred_class].item()
        
        # Безопасное получение названий классов
        true_name = CIFAR100_CLASSES[true_label] if true_label < len(CIFAR100_CLASSES) else f"Class_{true_label}"
        pred_name = CIFAR100_CLASSES[pred_class] if pred_class < len(CIFAR100_CLASSES) else f"Class_{pred_class}"
        
        print(f"  Image {idx+1}: True={true_name}, Pred={pred_name} (conf={confidence:.3f})")
        
        try:
            cam = gradcam.generate(img_tensor, target_class=pred_class)
            
            h, w = orig_img.shape[:2]
            cam_resized = cv2.resize(cam, (w, h))
            overlay = gradcam.generate_overlay(orig_img, cam_resized, alpha=0.5)
            
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            
            axes[0].imshow(orig_img)
            axes[0].set_title(f"Original: {true_name}", fontsize=10)
            axes[0].axis('off')
            
            axes[1].imshow(cam_resized, cmap='jet')
            axes[1].set_title("Grad-CAM Heatmap", fontsize=10)
            axes[1].axis('off')
            
            axes[2].imshow(overlay)
            axes[2].set_title(f"Overlay\nPred: {pred_name} ({confidence:.2f})", fontsize=10)
            axes[2].axis('off')
            
            plt.suptitle(f"Grad-CAM Visualization (α={alpha})", fontsize=12)
            plt.tight_layout()
            
            save_path = os.path.join(alpha_dir, f"gradcam_sample_{idx+1}_true_{true_name}_pred_{pred_name}.png")
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"    ✓ Saved: {save_path}")
            
        except Exception as e:
            print(f"    ✗ Error: {e}")
    
    create_summary_for_alpha(alpha, alpha_dir)


def create_summary_for_alpha(alpha, alpha_dir):
    """Создание сводного изображения со всеми Grad-CAM визуализациями для модели."""
    png_files = sorted(glob.glob(os.path.join(alpha_dir, "*.png")))
    png_files = [f for f in png_files if 'summary' not in f]
    
    if not png_files:
        return
    
    n_images = len(png_files)
    fig, axes = plt.subplots(n_images, 3, figsize=(12, 3 * n_images))
    
    if n_images == 1:
        axes = axes.reshape(1, -1)
    
    for i, png_file in enumerate(png_files):
        img = plt.imread(png_file)
        h = img.shape[0] // 3
        w = img.shape[1] // 3
        
        axes[i, 0].imshow(img[:h, :w, :])
        axes[i, 0].axis('off')
        axes[i, 1].imshow(img[:h, w:2*w, :])
        axes[i, 1].axis('off')
        axes[i, 2].imshow(img[:h, 2*w:, :])
        axes[i, 2].axis('off')
    
    axes[0, 0].set_title("Original", fontsize=10)
    axes[0, 1].set_title("Grad-CAM", fontsize=10)
    axes[0, 2].set_title("Overlay", fontsize=10)
    
    plt.suptitle(f"Grad-CAM Summary (α={alpha})", fontsize=14)
    plt.tight_layout()
    
    summary_path = os.path.join(alpha_dir, f"summary_alpha_{alpha}.png")
    plt.savefig(summary_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved summary: {summary_path}")


def main():
    """Основная функция."""
    print("="*60)
    print("GRAD-CAM VISUALIZATION FOR COURSEWORK (CIFAR-100)")
    print("="*60)
    
    latest_exp = find_latest_experiment_dir()
    if latest_exp:
        print(f"\nFound experiment directory: {latest_exp}")
    else:
        print(f"\nWarning: No experiment directory found in ./logs/")
    
    save_dir = "./results/gradcam"
    os.makedirs(save_dir, exist_ok=True)
    
    print("\nLoading test images from CIFAR-100...")
    images_tensor, original_images, labels, indices = get_test_images(num_images=6)
    print(f"Loaded {len(images_tensor)} images from CIFAR-100")
    
    print("\nSelected images:")
    for i, (idx, label) in enumerate(zip(indices, labels)):
        class_name = CIFAR100_CLASSES[label] if label < len(CIFAR100_CLASSES) else f"Class_{label}"
        print(f"  {i+1}. Image {idx}: {class_name} (class {label})")
    
    alphas = [1.0, 0.75, 0.5, 0.25]
    
    for alpha in alphas:
        run_gradcam_for_alpha(alpha, images_tensor, original_images, labels, save_dir)
    
    print("\n" + "="*60)
    print("GRAD-CAM GENERATION COMPLETED!")
    print(f"Results saved to: {save_dir}")
    print("="*60)


if __name__ == "__main__":
    main()