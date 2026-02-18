import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def preprocess_and_split(df, val_ratio=0.2, norm_params=None, is_test=False):
    """
    Applying preprocessing steps and splitting into train/validation sets.

    Parameters Explained:
    df: Dataframe (train or test)
    val_ratio: fraction of data to use for validation (only for training)
    norm_params: normalization parameters (calculated from training set, used for test set)
    is_test: if True, do not split into train/val, just preprocess and return X,y
    
    For TRAINING data (norm_params=None):
        1. Mark missing values
        2. Split into train/val BEFORE computing any statistics
        3. Compute normalization stats from TRAINING SPLIT ONLY
        4. Apply those stats to both train and val
    
    For TEST data (norm_params provided):
        1. Use the provided norm_params from training
        2. No splitting needed
    
    Why this matters:
        Computing stats from the full dataset before splitting means
        the validation set "leaks" information into the preprocessing,
        making validation accuracy an overly optimistic estimate.
    
    Returns:
        If training: X_train, y_train, X_val, y_val, norm_params
        If test:     X_test, y_test
    """
    CATEGORICAL = ['neighbourhood_group', 'room_type']
    NUMERIC     = ['minimum_nights', 'amenity_score',
                   'number_of_reviews', 'availability_365']
    TARGET      = 'price_class'
    df = df.copy()
    
    # 1. Mark Missing Values (same for train and test)
    for col in CATEGORICAL:
        df[col] = df[col].replace('', pd.NA)

    # 2. Split data before applying any fixation to prevent leakage
    if not is_test and norm_params is None:
        
        # Training mode: split first
        N   = len(df)
        idx = np.random.permutation(N)
        split_point = int((1 - val_ratio) * N)
        df_train = df.iloc[idx[:split_point]].reset_index(drop=True)
        df_val   = df.iloc[idx[split_point:]].reset_index(drop=True)
        print(f"\nSplit before computing stats:")
        print(f"  Train: {len(df_train)} samples")
        print(f"  Val:   {len(df_val)} samples")

        # 3. Compute normalization parameters from TRAINING SPLIT ONLY
        norm_params = {}

        # Mode for categoricals (from TRAINING only)
        for col in CATEGORICAL:
            train_vals = df_train[col].dropna()
            if len(train_vals) > 0:
                mode_val = train_vals.mode()[0]
            else:
                mode_val = ''  # fallback
            norm_params[f'{col}_mode'] = mode_val

        # Median, min, max for numerics (from TRAINING only)
        for col in NUMERIC:
            norm_params[f'{col}_median'] = df_train[col].median()
            norm_params[f'{col}_min']    = df_train[col].min()
            norm_params[f'{col}_max']    = df_train[col].max()
        print(f"\nNormalization statistics computed from training set only:")
        for col in NUMERIC:
            print(f"  {col:<20} min={norm_params[f'{col}_min']:>8.2f}  "
                  f"max={norm_params[f'{col}_max']:>8.2f}  "
                  f"median={norm_params[f'{col}_median']:>8.2f}")
                  
        # Fit scaler on TRAINING data only
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(df_train[NUMERIC])           # ← fit on train only
        norm_params['scaler'] = scaler          # ← store it          
        # Step 4: Apply normalization to both train and val using TRAINING stats
        X_train, y_train = _apply_preprocessing(df_train, norm_params, CATEGORICAL, NUMERIC, TARGET)
        X_val,   y_val   = _apply_preprocessing(df_val,   norm_params, CATEGORICAL, NUMERIC, TARGET)
        return X_train, y_train, X_val, y_val, norm_params
    else:
        # Test mode: just apply stats
        X, y = _apply_preprocessing(df, norm_params, CATEGORICAL, NUMERIC, TARGET)
        return X, y

def _apply_preprocessing(df, norm_params, CATEGORICAL, NUMERIC, TARGET):
    """
    Helper function that applies preprocessing using provided normalization parameters.
    This is called on both train and val splits (or test data).
    """
    df = df.copy()
    # 1. Fill missing values using normalization parameters (mode for categoricals, median for numerics)
    for col in CATEGORICAL:
        df[col] = df[col].fillna(norm_params[f'{col}_mode'])
    for col in NUMERIC:
        df[col] = df[col].fillna(norm_params[f'{col}_median'])
    # 2. Adding one hot encoding for categorical variables (after filling missing values)
    df = pd.get_dummies(df, columns=CATEGORICAL)
    # 3. Get all hot encoded columns (those that start with the categorical column names and have _{value} suffix)
    hot_encoded_cols = [c for c in df.columns if any(c.startswith(cat + '_') for cat in CATEGORICAL)]
    # # 4. Fill missing hot encoded columns with 0 (if any category value was missing in this split)
    if 'hot_encoded_cols' in norm_params:
        for col in norm_params['hot_encoded_cols']:
            if col not in df.columns:
                df[col] = 0
        hot_encoded_cols = norm_params['hot_encoded_cols']
    else:
        # First time (training) — store these column names
        norm_params['hot_encoded_cols'] = hot_encoded_cols
    # 5. Applying MinMax normalization using norm_params from training split only
    scaler = norm_params['scaler']
    df[NUMERIC] = scaler.transform(df[NUMERIC])
    # 6. Combine hot encoded columns and numeric columns for final feature set
    feature_cols = hot_encoded_cols + NUMERIC
    norm_params['feature_cols'] = feature_cols
    X = df[feature_cols].values.astype(np.float32)
    y = df[TARGET].values.astype(int)
    return X, y
