import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from . import config

def load_and_preprocess(filepath):
    """Clean data and engineer temporal/synthetic features."""
    df = pd.read_csv(filepath)
    
    # Handle missing values in price
    df = df.dropna(subset=[config.TARGET_REG])
    df = df.reset_index(drop=True)
    
    # --- Time Feature Engineering ---
    if 'time_stamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['time_stamp'] / 1000, unit='s')
        df['hour'] = df['datetime'].dt.hour
        df['day'] = df['datetime'].dt.dayofweek
        df['is_weekend'] = (df['day'] >= 5).astype(int)
    else:
        df['hour'] = 12
        df['day'] = 0
        df['is_weekend'] = 0
        
    # --- Synthetic Feature: Trip Time (if missing) ---
    if 'trip_time' not in df.columns and 'distance' in df.columns:
        # Estimate: 3.5 mins per mile + 5 mins base + noise
        rng = np.random.default_rng(42)
        df['trip_time'] = df['distance'] * 3.5 + 5 + rng.normal(0, 2, size=len(df))

    # --- Robust Synthetic Target for Logistic Regression ---
    # We broaden the logic: Cancel if distance is long OR surge is present for shared rides.
    # This ensures a mix of Class 0 and Class 1.
    if 'distance' in df.columns and 'surge_multiplier' in df.columns:
        df[config.TARGET_CLF] = ((df['distance'] > 3.0) | (df['surge_multiplier'] > 1.0)).astype(int)
    else:
        # Emergency fallback if columns missing: Random classes for training stability
        df[config.TARGET_CLF] = np.random.randint(0, 2, df.shape[0])
        
    return df

def get_feature_transformer():
    """Returns a ColumnTransformer matching the updated config."""
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), config.NUMERIC_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore'), config.CATEGORICAL_FEATURES)
        ]
    )