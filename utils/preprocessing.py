"""Simple preprocessing functions"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


def check_data_quality(df):
    """Check basic data quality"""
    print(f"Shape: {df.shape}")
    print(f"Missing: {df.isnull().sum().sum()}")
    print(f"Duplicates: {df.duplicated().sum()}")
    return df


def create_stress_categories(df):
    """Convert stress_level to categories (Low/Medium/High)"""
    df = df.copy()
    
    # Check the actual distribution first
    print("\nStress Level Distribution:")
    print(f"Min: {df['stress_level'].min()}")
    print(f"Max: {df['stress_level'].max()}")
    print(f"Mean: {df['stress_level'].mean():.2f}")
    
    # Use percentiles for thresholds
    low_threshold = df['stress_level'].quantile(0.33)
    high_threshold = df['stress_level'].quantile(0.67)
    
    # Create categories
    df['Stress_Category'] = pd.cut(
        df['stress_level'],
        bins=[-np.inf, low_threshold, high_threshold, np.inf],
        labels=['Low', 'Medium', 'High']
    )
    
    print("\n Stress categories created:")
    print(df['Stress_Category'].value_counts().sort_index())
    print(f"\nThresholds:")
    print(f"  Low: < {low_threshold:.2f}")
    print(f"  Medium: {low_threshold:.2f} - {high_threshold:.2f}")
    print(f"  High: > {high_threshold:.2f}")
    
    return df

def create_lifestyle_score(df):
    """
    Create Lifestyle Score
    """
    df = df.copy()
    
    # Simple weighted combination based on correlations
    df['Lifestyle_Score'] = (
        df['daily_pending_tasks'] * 0.80 + 
        df['interruptions'] * 0.28 -         # Positive correlation
        df['sleep_hours'] * 0.30 +          # Negative correlation
        df['fatigue_level'] * 0.08 +        # Weak positive
        df['coffee_cups'] * 0.06            # Weak positive
    )
    
    
    print("Lifestyle Score created")
    return df


def prepare_data(df, target='Stress_Category'):
    """Prepare data for modeling"""
    df = df.copy()
    
    # Create lifestyle score
    df = create_lifestyle_score(df)
    
    # Drop original stress_level and mood_score
    drop_cols = ['stress_level', 'mood_score']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # Encode categorical variables
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if target in cat_cols:
        cat_cols.remove(target)
    
    # One-hot encode
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    
    # Separate X and y
    X = df_encoded.drop(columns=[target])
    y = df_encoded[target]
    
    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y.astype(str))
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), 
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), 
        columns=X_test.columns,
        index=X_test.index
    )
    
    print(f"\n Data prepared: {len(X_train_scaled)} train, {len(X_test_scaled)} test")
    print(f" Features: {X_train_scaled.shape[1]}")
    print(f" Classes: {le.classes_}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, le