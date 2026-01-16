# Stress Level Prediction

Predict stress levels (Low/Medium/High) from lifestyle factors using machine learning.

## Overview

- **Dataset**: 2,000 records, 12 lifestyle features
- **Best Model**: Logistic Regression
- **Accuracy**: 85.8%
- **Key Finding**: Workload is the strongest stress predictor

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
cd notebooks
jupyter notebook 1_EDA.ipynb
jupyter notebook 2_data_preparation.ipynb
jupyter notebook 3_modeling.ipynb
jupyter notebook 4_evaluation.ipynb
```

## Project Structure

```
AI Project/
├── data/                      # Raw and processed data
├── notebooks/                 # Jupyter notebooks (1-4)
├── utils/                     # Helper functions
├── models/                    # Trained model
└── README.md
```

## Results

| Model                   | Accuracy     |
| ----------------------- | ------------ |
| **Logistic Regression** | **85.8%** ✅ |
| Random Forest           | 85.8%        |
| Gradient Boosting       | 84.2%        |
| XGBoost                 | 83.0%        |

**Winner**: Logistic Regression (simplest model, best interpretability)

## Key Insights

1. **Workload** (tasks + interruptions) → strongest predictor
2. **Sleep** → protective factor (-0.30 correlation)
3. **Simple models work best** when features are well-engineered

## Dependencies

```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
xgboost
```

Install: `pip install -r requirements.txt`

## Author

[Your Name]

## License

MIT
