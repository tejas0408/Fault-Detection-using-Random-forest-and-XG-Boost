# Power System Fault Detection & Classification

A machine learning pipeline for automatic detection and 12-class classification of electrical power transmission system faults using **Random Forest** and **XGBoost** with symmetrical components feature engineering and SHAP-based Explainable AI (XAI).

---

## 📌 Table of Contents
- [Overview](#overview)
- [Fault Classes Taxonomy](#fault-classes-taxonomy)
- [Tech Stack](#tech-stack)
- [Feature Engineering Pipeline](#feature-engineering-pipeline)
- [Model Architecture & Hyperparameter Tuning](#model-architecture--hyperparameter-tuning)
- [Model Evaluation & Explainable AI (XAI)](#model-evaluation--explainable-ai-xai)
- [Project Structure](#project-structure)
- [Getting Started & Installation](#getting-started--installation)
- [Results Summary](#results-summary)

---

## ⚡ Overview

Electrical power transmission grids require rapid, reliable detection and classification of line faults to trigger protective relays, isolate faulted lines, and prevent catastrophic grid failures or widespread blackouts.

This project implements an end-to-end Machine Learning pipeline (`ppd.py`) that processes 3-phase instantaneous voltage ($V_A, V_B, V_C$) and current ($I_A, I_B, I_C$) measurements. By applying electrical engineering transformations—including **Symmetrical Components (Fortescue Transformation)**, **Phase Unbalance Indicators**, and **Phase Energy Features**—the pipeline trains and compares high-performance Ensemble classifiers (**Random Forest** and **XGBoost**) across 12 distinct system states.

---

## 🏷️ Fault Classes Taxonomy

The system classifies 12 distinct power system operational and fault conditions:

| Fault Code | Fault Description | Category |
| :--- | :--- | :--- |
| **NF** | Normal Operation (No Fault) | Healthy State |
| **AG** | Phase A to Ground Fault | Single Line-to-Ground (SLG) |
| **BG** | Phase B to Ground Fault | Single Line-to-Ground (SLG) |
| **CG** | Phase C to Ground Fault | Single Line-to-Ground (SLG) |
| **AB** | Line-to-Line Fault (Phase A & B) | Line-to-Line (LL) |
| **BC** | Line-to-Line Fault (Phase B & C) | Line-to-Line (LL) |
| **CA** | Line-to-Line Fault (Phase C & A) | Line-to-Line (LL) |
| **ABG** | Double Line-to-Ground Fault (Phase A, B & Ground) | Double Line-to-Ground (DLG) |
| **ACG** | Double Line-to-Ground Fault (Phase A, C & Ground) | Double Line-to-Ground (DLG) |
| **BCG** | Double Line-to-Ground Fault (Phase B, C & Ground) | Double Line-to-Ground (DLG) |
| **ABC** | Three-Phase Symmetrical Line Fault | Three-Phase (LLL) |
| **ABCG** | Three-Phase-to-Ground Symmetrical Fault | Three-Phase-to-Ground (LLLG) |

---

## 🛠️ Tech Stack

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Data Processing & Math** | `pandas`, `numpy` |
| **Machine Learning** | `scikit-learn`, `xgboost` |
| **Model Interpretability (XAI)** | `shap` |
| **Data Visualization** | `matplotlib`, `seaborn` |

---

## ⚙️ Feature Engineering Pipeline

Raw instantaneous voltage and current measurements are enriched with physics-informed domain features before model training:

1. **RMS Voltages & Currents**:
   $$\text{I}_{\text{rms}} = \sqrt{\frac{I_A^2 + I_B^2 + I_C^2}{3}}, \quad \text{V}_{\text{rms}} = \sqrt{\frac{V_A^2 + V_B^2 + V_C^2}{3}}$$

2. **Phase Difference Magnitudes**:
   - Current differences: $|I_A - I_B|$, $|I_B - I_C|$, $|I_C - I_A|$
   - Voltage differences: $|V_A - V_B|$, $|V_B - V_C|$, $|V_C - V_A|$

3. **Symmetrical Components (Fortescue Transformation)**:
   Using phase rotation operator $a = e^{j 120^\circ} = -0.5 + j 0.866$:
   - **Positive Sequence Current ($I_{\text{pos}}$)**: $\left|\frac{I_A + a I_B + a^2 I_C}{3}\right|$
   - **Negative Sequence Current ($I_{\text{neg}}$)**: $\left|\frac{I_A + a^2 I_B + a I_C}{3}\right|$
   - **Zero Sequence Current ($I_{\text{zero}}$)**: $\left|\frac{I_A + I_B + I_C}{3}\right|$

4. **Total Instantaneous Power**:
   $$\text{Power} = V_A I_A + V_B I_B + V_C I_C$$

5. **Voltage & Current Unbalance**:
   Standard deviation across 3-phase magnitudes $\sigma(V_A, V_B, V_C)$ and $\sigma(I_A, I_B, I_C)$.

6. **Inter-Phase Ratios & Zero Sequence Ratio**:
   - $I_A / I_B$, $I_B / I_C$, $I_C / I_A$, $V_A / V_B$, $V_B / V_C$, $V_C / V_A$ (with $\epsilon = 10^{-6}$ for numerical stability).
   - Zero sequence ratio: $I_{\text{zero}} / I_{\text{rms}}$.

7. **Energy Metrics**:
   Squaring individual phase quantities ($I_A^2, I_B^2, I_C^2, V_A^2, V_B^2, V_C^2$).

> Raw signals ($V_A, V_B, V_C, I_A, I_B, I_C$) are dropped to force the estimators to train strictly on normalized, invariant engineered domain features.

---

## 🤖 Model Architecture & Hyperparameter Tuning

### Data Splitting
- **Stratified Shuffle Split**: 80% Training, 20% Testing (`test_size=0.2`, `random_state=42`) ensuring balanced representation of all 12 fault types.

### 1. Random Forest Classifier
- **Estimators**: 1200 trees (`n_estimators=1200`)
- **Max Features**: Square root (`max_features="sqrt"`)
- **Parallelization**: Fully parallelized across CPU cores (`n_jobs=-1`)

### 2. XGBoost Classifier (Tuned)
- **Objective**: Multi-class softmax (`objective="multi:softmax"`, `num_class=12`)
- **Tree Algorithm**: Histogram-based (`tree_method="hist"`)
- **Hyperparameter Optimization**: `RandomizedSearchCV` cross-validation over:
  - `max_depth` $\in [4, 6, 8]$
  - `subsample` $\in [0.8, 0.9]$
  - `colsample_bytree` $\in [0.8, 0.9]$
  - `gamma` $\in [0, 0.1]$
- **Final Hyperparameters**: Tuned model configured with `n_estimators=1500`, `learning_rate=0.05`, `reg_lambda`, `reg_alpha`.

---

## 📊 Model Evaluation & Explainable AI (XAI)

The pipeline incorporates evaluation and interpretability tools:

- **Metrics Evaluated**:
  - Accuracy
  - Weighted Precision
  - Weighted Recall
  - Weighted F1 Score
  - Per-class F1 Score and classification reports
- **Cross-Validation Stability**: 3-Fold `StratifiedKFold` cross-validation to verify generalization stability across data splits.
- **Diagnostic Visualizations**:
  - Comparative Performance Bar Charts
  - Normalized Confusion Matrices (Random Forest vs XGBoost)
  - Per-class F1 Score distribution plots (identifying hardest-to-classify fault modes)
  - Gini / Gain Feature Importance Comparisons
- **Explainable AI (SHAP)**:
  - `shap.TreeExplainer` visualization on sampled test sets.
  - Summary dot plots and bar plots demonstrating feature contributions to decision boundaries.

---

## 📂 Project Structure

```
Fault-Detection-using-Random-forest-and-XG-Boost/
│
├── ppd.py          # Complete pipeline: data loading, feature engineering, model training, tuning, evaluation & SHAP plots
└── README.md       # Detailed project documentation
```

---

## 🚀 Getting Started & Installation

### Prerequisites
Ensure Python 3.8+ is installed on your machine.

### Installation
Clone the repository and install required packages:

```bash
git clone https://github.com/tejas0408/Fault-Detection-using-Random-forest-and-XG-Boost.git
cd Fault-Detection-using-Random-forest-and-XG-Boost

pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
```

### Running the Pipeline
Place the fault dataset CSV files (`NF.csv`, `AB.csv`, `ABC.csv`, etc.) in the project directory, then run:

```bash
python ppd.py
```

---

## 🎯 Results Summary

- Both **Random Forest** and **XGBoost** achieve high accuracy (>98%+) across all 12 fault conditions.
- **Symmetrical Components** ($I_{\text{zero}}$, $I_{\text{neg}}$, $I_{\text{pos}}$) and **Current Unbalance** emerge as the most impactful features according to SHAP explainability analysis.
