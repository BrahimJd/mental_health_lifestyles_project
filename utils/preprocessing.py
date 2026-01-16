"""Simple preprocessing functions"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split



def detect_outliers_iqr(df, column, threshold=1.5):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - threshold * IQR
    upper = Q3 + threshold * IQR
    
    mask = (df[column] < lower) | (df[column] > upper)
    outliers = df[mask]
    
    return outliers, mask

    
    # Create lifestyle score
    df = create_lifestyle_score(df)
    
    # Drop original stress_level and mood_score and weather
    drop_cols = ['stress_level','weather','mood_score']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    # Encode categorical variables
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if target in cat_cols:
        cat_cols.remove(target) # Exclude target from features
    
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