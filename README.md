# Stress Level Prediction - AI Mental Health Project

## Overview

Machine learning project to predict stress levels based on lifestyle factors using Random Forest Regression.

## Dataset

- **Source:** Stress_Lifestyle_Dataset.csv
- **Samples:** 2000
- **Features:** 11 (sleep, exercise, tasks, etc.)
- **Target:** Stress level (0-10)

## Environment Setup

### Create virtual environment:

```bash
python -m venv ml_mental_health
source ml_mental_health/bin/activate  # Linux/Mac
# OR
ml_mental_health\Scripts\activate  # Windows
```

### Install dependencies:

```bash
pip install -r requirements.txt
```

## Project Structure

```
AI Project/
├── data/
│   ├── Stress_Lifestyle_Dataset.csv
│   └── processed/
├── notebooks/
│   ├── 1_EDA.ipynb
│   ├── 2_data_preparation.ipynb
│   ├── 3_modeling.ipynb
│   └── 4_evaluation.ipynb
├── utils/
│   ├── preprocessing.py
│   └── visualization.py
├── models/
│   └── best_model.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

### 1. Run notebooks in order:

```bash
jupyter lab
```

Then open and run in sequence:

1. `1_EDA.ipynb` - Exploratory Data Analysis
2. `2_data_preparation.ipynb` - Data Preprocessing
3. `3_modeling.ipynb` - Model Training
4. `4_evaluation.ipynb` - Model Evaluation

### 2. Launch web app:

```bash
streamlit run app.py
```

Visit `http://localhost:8501` in your browser.

## Results

- **Best Model:** Random Forest Regressor
- **R² Score:** 0.922 (92.2% accuracy)
- **MAE:** 0.282 stress units
- **Training Samples:** 1592 (after removing 8 invalid rows)
- **Test Samples:** 400

## Key Findings

- **Daily tasks** have 80% positive correlation with stress (dominant factor)
- **Sleep hours** reduce stress (-30% correlation)
- **Interruptions** increase stress (28% correlation)
- **Exercise** has minimal impact (correlation = 0.01)
- **Diet quality** is NOT significant (p = 0.57)
- **Weather** has no effect (p = 0.99)

## Model Comparison

| Model             | MAE       | R² Score  |
| ----------------- | --------- | --------- |
| Linear Regression | 0.532     | 0.800     |
| Ridge Regression  | 0.532     | 0.800     |
| **Random Forest** | **0.282** | **0.922** |

**Random Forest achieved 47% better accuracy than linear models.**

## Features Used

1. sleep_hours
2. exercise_minutes
3. daily_pending_tasks
4. screen_time
5. social_hours
6. coffee_cups
7. fatigue_level
8. interruptions
9. mood_score
10. diet_quality (categorical)
11. weather (categorical)
12. Lifestyle_Score (engineered feature - 93% importance)

## Technologies Used

- Python 3.13
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Streamlit
- Jupyter Lab

## Project Workflow

1. **EDA** - Analyzed 2000 samples, found key correlations
2. **Preprocessing** - Cleaned data, removed 8 invalid rows, feature engineering
3. **Modeling** - Trained 3 models, Random Forest performed best (R² = 0.922)
4. **Evaluation** - Validated with test set, analyzed residuals by stress category
5. **Deployment** - Built interactive web app with Streamlit

## Practical Recommendations

Based on data analysis, stress can be reduced by:

1. **Task Management** - Limit daily tasks to <10 (correlation: 0.80)
2. **Sleep Hygiene** - Aim for 7-8 hours (correlation: -0.30)
3. **Minimize Interruptions** - Reduce disruptions (correlation: 0.28)

**Note:** Exercise, diet, and weather showed minimal/no correlation with stress in this dataset.
