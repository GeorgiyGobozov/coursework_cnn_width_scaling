# Исследование влияния количества каналов в скрытых слоях CNN на компромисс между точностью и вычислительной сложностью

Курсовая работа по дисциплине «Нейронные сети и глубокое обучение»

**Автор:** Гобозов Г. А.
**Группа:** М-РИТ-25-1
**Руководитель:** проф. Седых И. А.
**Год:** 2026

---

## 📌 Аннотация

В данной работе проведено исследование влияния ширины сверточной нейронной сети (количества каналов в скрытых слоях) на компромисс между точностью классификации и вычислительной сложностью. В качестве базовой архитектуры выбрана ResNet-18, модифицированная путем равномерного масштабирования количества каналов с коэффициентами α = {1.0, 0.75, 0.5, 0.25}. Эксперименты проводились на наборе данных CIFAR-100 (100 классов).

**Ключевые результаты:**
- Уменьшение ширины на 25% (α=0.75) позволяет сократить FLOPs на 44% и параметры на 44% при потере точности всего 1.71%
- При экстремальном сжатии (α=0.25) FLOPs сокращаются на 94% при снижении точности на 9.67%
- Абляционный анализ подтвердил важность residual connections (падение точности на 5.5-6.3% при их удалении)

---

## 📊 Результаты экспериментов

### Сравнение точности и вычислительной сложности

| α | Каналы слоев | Параметры (M) | GFLOPs | Время (с) | Top-1 Acc (%) |
|---|--------------|---------------|--------|-----------|---------------|
| 1.00 | [64,128,256,512] | 11.22 | 0.557 | 1305 | **71.46** |
| 0.75 | [48,96,192,384] | 6.32 | 0.314 | 1053 | **69.75** |
| 0.50 | [32,64,128,256] | 2.82 | 0.140 | 765 | **67.93** |
| 0.25 | [16,32,64,128] | 0.71 | 0.035 | 943 | **61.79** |

### График зависимости Accuracy от FLOPs

![Accuracy vs FLOPs](results/figures/accuracy_vs_flops.png)

*Рисунок 1 — Зависимость точности классификации от вычислительной сложности (FLOPs)*

---

## 📈 Кривые обучения

### α=1.0
![Learning curves α=1.0](results/figures/learning_curves_alpha_1.0.png)

### α=0.75
![Learning curves α=0.75](results/figures/learning_curves_alpha_0.75.png)

### α=0.5
![Learning curves α=0.5](results/figures/learning_curves_alpha_0.5.png)

### α=0.25
![Learning curves α=0.25](results/figures/learning_curves_alpha_0.25.png)

---

## 🔬 Абляционный анализ (Residual Connections)

| Модель | С residual (%) | Без residual (%) | Разница (%) |
|--------|----------------|------------------|-------------|
| α=1.0 | 71.46 | 65.96 | **+5.50** |
| α=0.5 | 67.93 | 61.60 | **+6.33** |

![Ablation Study](results/ablation/ablation_study_cifar100.png)

*Рисунок 2 — Сравнение точности моделей с residual connections и без них*

---

## 👁️ Визуализация фильтров первого слоя

### α=1.0
![Filters α=1.0](results/figures/filters_alpha_1.0.png)

### α=0.75
![Filters α=0.75](results/figures/filters_alpha_0.75.png)

### α=0.5
![Filters α=0.5](results/figures/filters_alpha_0.5.png)

### α=0.25
![Filters α=0.25](results/figures/filters_alpha_0.25.png)

---

## 🎯 Grad-CAM визуализация

### α=1.0
![Grad-CAM α=1.0](results/gradcam/alpha_1.0/summary_alpha_1.0.png)

### α=0.75
![Grad-CAM α=0.75](results/gradcam/alpha_0.75/summary_alpha_0.75.png)

### α=0.5
![Grad-CAM α=0.5](results/gradcam/alpha_0.5/summary_alpha_0.5.png)

### α=0.25
![Grad-CAM α=0.25](results/gradcam/alpha_0.25/summary_alpha_0.25.png)

### Сравнение предсказаний моделей

| Изображение | Истинный класс | α=1.0 | α=0.75 | α=0.5 | α=0.25 |
|-------------|----------------|-------|--------|-------|--------|
| 1 | mountain | road | man | man | train |
| 2 | forest | ✅ forest | ✅ forest | ✅ forest | ✅ forest |
| 3 | seal | otter | otter | otter | turtle |
| 4 | mushroom | ✅ mushroom | ✅ mushroom | ✅ mushroom | ✅ mushroom |
| 5 | sea | ✅ sea | ✅ sea | ✅ sea | ✅ sea |
| 6 | tulip | bee | bee | spider | spider |

---

## 📁 Структура проекта

```
coursework_cnn_width_scaling/
├── models/
│   ├── resnet.py              # Масштабируемая ResNet-18
│   └── basic_block.py         # BasicBlock с residual connection
├── training/
│   ├── trainer.py             # Класс для обучения
│   └── metrics.py             # Метрики оценки
├── evaluation/
│   └── flops_calculator.py    # Расчет FLOPs
├── visualization/
│   ├── gradcam.py             # Grad-CAM визуализация
│   ├── filters_viz.py         # Визуализация фильтров
│   ├── learning_curves.py     # Графики обучения
│   └── results_plots.py       # Accuracy vs FLOPs
├── experiments/
│   └── run_experiments.py     # Запуск экспериментов
├── run_ablation.py            # Абляционный анализ
├── run_gradcam.py             # Grad-CAM генерация
├── config.py                  # Конфигурация
├── requirements.txt           # Зависимости
└── .gitignore                 # Игнорируемые файлы
```

---

## 🚀 Запуск экспериментов

### Установка зависимостей
```bash
pip install -r requirements.txt
```

### Запуск всех экспериментов
```bash
python experiments/run_experiments.py
```

### Запуск абляционного анализа
```bash
python run_ablation.py
```

### Генерация Grad-CAM визуализаций
```bash
python run_gradcam.py
```

---

## 📝 Основные выводы

1. **Оптимальный компромисс:** конфигурация α=0.75 позволяет сократить FLOPs на 44% при потере точности всего 1.71%
2. **Нелинейная зависимость:** в диапазоне α=0.75–1.0 наблюдается «плато», где значительное снижение сложности сопровождается минимальной потерей качества
3. **Важность residual connections:** удаление skip connections снижает точность на 5.5-6.3%

---
## 📚 Литература

1. Krizhevsky A., et al. ImageNet Classification with Deep Convolutional Neural Networks // NIPS. 2012.
2. Simonyan K., Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition // ICLR. 2015.
3. He K., et al. Deep Residual Learning for Image Recognition // CVPR. 2016.
4. Zagoruyko S., Komodakis N. Wide Residual Networks // BMVC. 2016.
5. Xie S., et al. Aggregated Residual Transformations for Deep Neural Networks // CVPR. 2017.
6. Tan M., Le Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks // ICML. 2019.
```

---
