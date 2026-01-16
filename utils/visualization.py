"""Visualization functions"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_distribution(df, column, title='Distribution'):
    """Plot distribution of a variable"""
    plt.figure(figsize=(10, 6))
    plt.hist(df[column], bins=30, color='steelblue', edgecolor='black')
    plt.axvline(df[column].mean(), color='red', linestyle='--', 
                label=f'Mean: {df[column].mean():.2f}')
    plt.title(title)
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df):
    """Plot correlation heatmap"""
    numerical = df.select_dtypes(include=['int64', 'float64'])
    corr = numerical.corr()
    
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.show()
    
    return corr


def plot_model_comparison(results):
    """Compare model accuracies"""
    plt.figure(figsize=(10, 6))
    models = list(results.keys())
    scores = list(results.values())
    
    plt.bar(models, scores, color=['steelblue', 'coral'])
    plt.ylabel('Accuracy')
    plt.title('Model Comparison')
    plt.ylim(0, 1)
    
    for i, v in enumerate(scores):
        plt.text(i, v + 0.01, f'{v:.4f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10):
    """Plot feature importance"""
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(top_n)
    
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df['Feature'], importance_df['Importance'])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Important Features')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
    
    return importance_df