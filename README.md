# Diabetic Retinopathy Detection using EfficientNetB3

This project implements a deep learning model based on **EfficientNetB3** for detecting **diabetic retinopathy (DR)** from retinal fundus images.  
It is inspired by the [APTOS 2019 Blindness Detection Challenge](https://www.kaggle.com/competitions/aptos2019-blindness-detection/), where the goal was to classify images of retinas into five levels of DR severity.

<img width="1094" height="250" alt="image" src="https://github.com/user-attachments/assets/a44341c0-3822-4d9a-985f-29872d45fe68" />

---

## Overview

Diabetic Retinopathy is a major cause of vision loss, and early detection can prevent severe damage.  
This project uses **transfer learning with EfficientNetB3**, a convolutional neural network architecture developed by Google AI, to perform **regression-based severity prediction** (values from 0–4) that are later rounded to the nearest integer.

The approach focuses on:
- Robust data preprocessing and augmentation  
- Fine-tuning EfficientNetB3 on DR datasets  
- Optimizing **Mean Squared Error (MSE)** as the loss  
- Evaluating using **Quadratic Weighted Kappa (QWK)**  
- Visualizing model focus regions using **Grad-CAM** (not implemented yet)

---

##  Model Architecture

The architecture follows this structure:
1. Pretrained **EfficientNetB3** backbone (ImageNet weights)  
2. Global Average Pooling  
3. Dropout + Batch Normalization for regularization  
4. Dense(5, activation=ELU) → Dense(1, activation=Linear) for regression output  

---

## Data Preprocessing

Each image is:
- Resized to **300×300** (EfficientNetB3 input size)  
- Normalized by dividing pixel values by 255  
- Augmented using:
  - Random rotations (up to 90°)
  - Horizontal & vertical flips
  - Random zoom and brightness adjustments  

---

## Training Strategy

The model was trained in **three stages:**

### 1. Warm-up Phase
- Trains only top layers with a small learning rate (`1e-6`)

### 2. Pretraining Phase
- Trained for **5 epochs** on older DR datasets (~35k images)  
- Learning rate: `1e-4`

### 3. Fine-tuning Phase
- Unfrozen all layers and trained on APTOS 2019 dataset  
- Used `ReduceLROnPlateau` and `ModelCheckpoint` callbacks  
- Trained for **20 epochs**

---

## Evaluation

The model is evaluated using **Quadratic Weighted Kappa (QWK)**.

| Dataset | QWK Score |
|----------|------------|
| Training Set | 0.89 |
| Validation Set | 0.87 |

> These numbers will vary slightly depending on training conditions.

---

##  Future Work

Although the model performs well, there are several directions for improvement:
-  **Grad-CAM Visualization:** Implementing Grad-CAM to visualize important retinal regions and improve model interpretability.  
-  **Hyperparameter Optimization:** Fine-tuning learning rates, dropout ratios, and augmentation parameters.  
-  **Model Deployment:** Building a simple web-based interface for clinical testing or demonstration.

---

## Results Summary

-   Achieved competitive QWK score comparable to top APTOS kernels  
-   EfficientNetB3 proved lightweight and effective for limited medical data  
-   Clear potential for further enhancement with visualization and larger datasets  

---

## Tech Stack

- **Framework:** TensorFlow / Keras  
- **Model:** EfficientNetB3  
- **Preprocessing:** OpenCV, Pillow, and Keras ImageDataGenerator  
- **Metrics:** Quadratic Weighted Kappa (via scikit-learn)  
- **Visualization:** Matplotlib (Grad-CAM planned for future)  

---

## 🪪 License

This project is licensed under the **MIT License**.  
You are free to use and modify the code for research and educational purposes.

---

##  Acknowledgements

- [APTOS 2019 Blindness Detection Dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection)  
- [EfficientNet Paper (Google AI, 2019)](https://arxiv.org/abs/1905.11946)  
- [Keras Implementation of EfficientNet](https://github.com/qubvel/efficientnet)
