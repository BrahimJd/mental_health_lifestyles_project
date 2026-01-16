# Stress Level Prediction from Lifestyle Factors

A machine learning project that predicts stress levels (Low/Medium/High) from lifestyle and behavioral patterns.

## 📋 Project Overview

This project analyzes how lifestyle factors like sleep, workload, and exercise correlate with stress levels. We built a classification model that achieves **85.8% accuracy** in predicting stress categories.

### Key Findings

- **Workload** (daily pending tasks) is the strongest stress predictor (0.80 correlation)
- **Sleep duration** shows protective effect against stress (-0.30 correlation)
- **Interruptions** compound stress independent of task volume (0.28 correlation)
- Exercise duration alone shows negligible impact on stress (0.01 correlation)

## 🗂️ Project Structure

```
AI Project/
├── data/
│   ├── Stress_Lifestyle_Dataset.csv       # Raw dataset (5,000 records)
│   ├── processed/                          # Prepared data for modeling
│   │   ├── X_train.csv
│   │   ├── X_test.csv
│   │   ├── y_train.csv
│   │   ├── y_test.csv
│   │   └── label_encoder.pkl
│   ├── correlation_matrix.csv              # EDA results
│   └── summary_stats.csv
├── notebooks/
│   ├── 1_EDA.ipynb                        # Exploratory Data Analysis
│   ├── 2_data_preparation.ipynb           # Data preprocessing
│   ├── 3_modeling.ipynb                   # Model training
│   └── 4_evaluation.ipynb                 # Performance evaluation
├── utils/
│   ├── preprocessing.py                   # Data transformation functions
│   └── visualization.py                   # Plotting functions
├── models/
│   └── best_model.pkl                     # Trained Random Forest model
├── requirements.txt                        # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip package manager

### Installation

1. Clone the repository

```bash
git clone <your-repo-url>
cd "AI Project"
```

2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

### Running the Project

Execute notebooks in order:

```bash
# 1. Exploratory Data Analysis
jupyter notebook notebooks/1_EDA.ipynb

# 2. Data Preparation
jupyter notebook notebooks/2_data_preparation.ipynb

# 3. Model Training
jupyter notebook notebooks/3_modeling.ipynb

# 4. Evaluation
jupyter notebook notebooks/4_evaluation.ipynb
```

## 📊 Methodology

### 1. Data Preparation

- **Target Creation**: Converted continuous stress scores to 3 balanced categories using percentile-based thresholds (33rd/67th percentiles)
- **Feature Engineering**: Created correlation-weighted Lifestyle_Score combining workload, sleep, interruptions, fatigue, and caffeine
- **Encoding**: One-hot encoding for categorical variables, StandardScaler for numerical features
- **Split**: 80/20 train-test split with stratification

### 2. Models

- **Baseline**: Logistic Regression (~78-82% accuracy)
- **Improved**: Random Forest Classifier (100 trees, max_depth=20)
  - Final accuracy: **85.8%**
  - Balanced performance across all stress categories

### 3. Key Features (by importance)

1. **Lifestyle_Score** (41.7%) - Engineered composite metric
2. **Daily pending tasks** (19.1%) - Workload indicator
3. **Sleep hours** (9.7%) - Rest and recovery
4. **Fatigue level** (5.2%)
5. **Exercise minutes** (4.9%)

## 📈 Results

| Metric           | Value |
| ---------------- | ----- |
| Overall Accuracy | 85.8% |
| Precision (avg)  | ~85%  |
| Recall (avg)     | ~85%  |
| F1-Score (avg)   | ~85%  |

**Confusion Matrix**: Model shows consistent performance across Low/Medium/High categories with minimal misclassification.

## 🔍 Technical Highlights

### Modular Code Architecture

- **Reusable functions** in `utils/` modules
- **Clean notebook structure** following ML pipeline
- **Version control** ready with Git

### Feature Engineering

- Correlation-based weighting for Lifestyle_Score
- Preserved original features for maximum information
- Data leakage prevention (dropped mood_score)

### Model Selection Rationale

- Random Forest chosen for:
  - Non-linear relationship handling
  - Feature importance interpretability
  - Robustness to outliers
  - Strong performance on moderate-sized datasets

## 💡 Insights & Recommendations

### For Stress Reduction:

1. **Prioritize workload management** - strongest predictor
2. **Ensure 7-9 hours of sleep** - protective factor
3. **Minimize interruptions** - compound stress effect
4. **Focus on exercise quality**, not just duration

## 📦 Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
jupyter>=1.0.0
```
