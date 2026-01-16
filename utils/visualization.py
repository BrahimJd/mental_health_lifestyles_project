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

