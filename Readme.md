# AI600 Assignment 1: Deep Learning – Two-Layer MLP from Scratch

## Author
Muhammad Sami Ul Basit (25280025)

---

## Overview
This project implements a two-layer Multilayer Perceptron (MLP) from scratch for multi-class classification on an Airbnb dataset. The assignment covers data analysis, preprocessing, model implementation, training, evaluation, and gradient-based feature attribution.

---

## 1. Data Analysis and Preprocessing
- **Dataset:** 41,348 rows, 7 columns (categorical, numerical, and target).
- **Missing Values:**
  - Categorical: Filled with mode of training set.
  - Numerical: Filled with median (robust to outliers).
- **Encoding:** One-hot encoding for categorical features.
- **Normalization:** MinMax scaling for numerical features.
- **Class Imbalance:** Target variable is imbalanced (majority: Moderate, minority: Luxury).
- **Feature Insights:**
  - `amenity_score` is highly predictive of `price_class` (possible data leakage).
  - Other features show weak correlations.

---

## 2. Model Architecture
- **Input:** 12 features (after encoding)
- **Hidden Layers:**
  - Layer 1: 12 units
  - Layer 2: 8 units
- **Output:** 4 classes (multi-class)
- **Activations:** Sigmoid and ReLU (compared)
- **Training:**
  - 80/20 train/validation split
  - 700 iterations
  - Cross-entropy loss
  - Xavier/He initialization

---

## 3. Results & Analysis
- **Performance:**
  - Sigmoid: Train/Val Acc ≈ 0.80, Test Acc ≈ 0.43
  - ReLU: Train/Val Acc ≈ 0.78, Test Acc ≈ 0.46
- **Observation:**
  - High train/val accuracy, low test accuracy → distribution shift, not overfitting.
  - Model over-relies on `amenity_score` (fragile to distribution changes).
- **Gradient Analysis:**
  - Sigmoid: More vanishing gradients.
  - ReLU: More distributed feature attributions.

---

## 4. Gradient-Based Feature Attribution
- **Method:** Modified backward pass to compute $\frac{\partial o_m}{\partial x}$ for the winning class.
- **Feature Importance:**
  - Absolute value of input gradient per feature.
  - Global importance: Average over correctly classified samples.
- **Result:** `amenity_score` dominates; ReLU distributes attribution more than Sigmoid.

---

## 5. Generalization & Mitigation
- **Issue:** Model fails on test set due to over-reliance on a single feature and possible distribution shift.
- **Mitigation:**
  - Feature regularization (L1/L2, dropout)
  - Domain-invariant training
  - Careful normalization (use train stats for test set)

---

## 6. Theoretical Questions
- **Bias Sharing:**
  - Shared bias receives gradient from both layers, inflating update magnitude and coupling optimization.
  - Can slow convergence and reduce model flexibility.

---

## Output Files
All result figures and plots are in the `Output/` folder:
- Data summaries, missing values, class distributions
- Feature-target relationships
- Training/validation/test results
- Gradient-based feature attribution

---

## How to Run
1. Install dependencies (see requirements.txt or use pip):
   ```bash
   pip install numpy pandas matplotlib seaborn
   ```
2. Run the main script:
   ```bash
   python main.py
   ```
3. Outputs and figures will be saved in the `Output/` directory.

---

## Contact
For questions, contact: Muhammad Sami Ul Basit
