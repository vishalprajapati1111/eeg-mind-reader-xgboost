"""
train_xgboost.py
Trains an optimized XGBoost Regressor on the extracted DEAP features.
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb

def train_model():
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xgboost_features_s01.csv')
    print(f"Loading features from {data_path}...")
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please run build_xgboost_features.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    # Split X and y (Exclude 'Trial' metadata and 'Arousal' target)
    X = df.drop(columns=['Arousal', 'Trial']).values
    y = df['Arousal'].values
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    # Train/Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Standardize Features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # The XGBoost Engine
    print("Training XGBRegressor...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluation
    y_pred = model.predict(X_test_scaled)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n" + "=" * 50)
    print(" Evaluation Metrics")
    print("=" * 50)
    print(f"  MSE: {mse:.4f}")
    print(f"  R² : {r2:.4f}")
    print("=" * 50)
    
    print("\n" + "=" * 50)
    print(" Sanity Check (5 random samples)")
    print("=" * 50)
    print(f"  {'Actual':>8}  {'Predicted':>10}  {'Error':>8}")
    print("  " + "-" * 32)
    
    rng = np.random.default_rng(seed=0)
    indices = rng.choice(len(y_test), size=5, replace=False)
    
    for idx in indices:
        act = y_test[idx]
        pred = y_pred[idx]
        err = abs(act - pred)
        print(f"  {act:>8.2f}  {pred:>10.2f}  {err:>8.3f}")
        
    print("\nTraining complete.")

if __name__ == "__main__":
    train_model()
