"""
feature_engineering.py — Step 2: Feature Engineering for NSL-KDD.

Removes highly correlated features (>0.95) and adds 3 engineered features:
byte_ratio, connection_rate, error_rate.
"""

import numpy as np
import pandas as pd


def drop_correlated_features(X, feature_names, threshold=0.95):
    """
    Drop one feature from each pair with Pearson correlation > threshold.

    Why drop highly correlated features?
    - Redundant features inflate model complexity without adding information
    - They can cause instability in some models (e.g., logistic regression)
    - Removing them speeds up training and reduces overfitting risk

    Returns: filtered array, updated feature names, list of dropped features
    """
    df = pd.DataFrame(X, columns=feature_names)
    corr_matrix = df.corr().abs()

    # Get upper triangle (avoid duplicate pairs)
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    # Find features with correlation > threshold
    dropped = []
    drop_reasons = {}
    for col in upper.columns:
        correlated_with = upper.index[upper[col] > threshold].tolist()
        if correlated_with:
            # Drop this column — it's redundant with the correlated partner(s)
            dropped.append(col)
            partner = correlated_with[0]
            corr_val = corr_matrix.loc[partner, col]
            drop_reasons[col] = (
                f"Dropped '{col}' (corr={corr_val:.3f} with '{partner}'): "
                f"nearly identical information — keeping '{partner}' is sufficient"
            )

    # Print documented reasons for each drop
    if dropped:
        print(f"\n[CORR] Dropping {len(dropped)} features with correlation > {threshold}:")
        for col, reason in drop_reasons.items():
            # WHY each feature was dropped — documented as requested
            print(f"  - {reason}")
    else:
        print(f"[CORR] No features exceeded correlation threshold of {threshold}")

    remaining = [f for f in feature_names if f not in dropped]
    df_filtered = df[remaining]

    return df_filtered.values, remaining, dropped


def add_engineered_features(X, feature_names):
    """
    Add 3 new features derived from existing network connection attributes.

    1. byte_ratio = src_bytes / (dst_bytes + 1)
       WHY: Measures traffic asymmetry. Normal connections have balanced
       byte flow; attacks like DoS send lots but receive little.

    2. connection_rate = count / (srv_count + 1)
       WHY: High ratio = many connections but few to same service,
       typical of port scanning (Probe attacks).

    3. error_rate = serror_rate + rerror_rate
       WHY: Combined SYN and REJ error rates. High values indicate
       failed connection attempts — hallmark of scanning/DoS.
    """
    df = pd.DataFrame(X, columns=feature_names)

    # Get column indices — these features exist in the original NSL-KDD set
    src_idx = feature_names.index("src_bytes")
    dst_idx = feature_names.index("dst_bytes")
    count_idx = feature_names.index("count")
    srv_count_idx = feature_names.index("srv_count")
    serror_idx = feature_names.index("serror_rate")
    rerror_idx = feature_names.index("rerror_rate")

    # byte_ratio: asymmetric traffic is suspicious
    byte_ratio = X[:, src_idx] / (X[:, dst_idx] + 1)

    # connection_rate: spread across services indicates scanning
    connection_rate = X[:, count_idx] / (X[:, srv_count_idx] + 1)

    # error_rate: combined error rate captures failed connection patterns
    error_rate = X[:, serror_idx] + X[:, rerror_idx]

    X_new = np.column_stack([X, byte_ratio, connection_rate, error_rate])
    new_names = feature_names + ["byte_ratio", "connection_rate", "error_rate"]

    print(f"\n[FEAT] Added 3 engineered features: byte_ratio, connection_rate, error_rate")
    print(f"[FEAT] Final feature count: {len(new_names)}")

    return X_new, new_names


def engineer_features(X_train, X_test, feature_names):
    """
    Full feature engineering pipeline:
    1. Drop highly correlated features (>0.95)
    2. Add 3 new engineered features
    Applied consistently to both train and test.
    """
    # Step 1: Remove correlated features (based on training data correlations)
    X_train_filtered, remaining_names, dropped = drop_correlated_features(
        X_train, feature_names, threshold=0.95
    )

    # Apply same drops to test set
    df_test = pd.DataFrame(X_test, columns=feature_names)
    X_test_filtered = df_test[remaining_names].values

    # Step 2: Add engineered features
    X_train_final, final_names = add_engineered_features(
        X_train_filtered, remaining_names
    )
    X_test_final, _ = add_engineered_features(
        X_test_filtered, remaining_names
    )

    return X_train_final, X_test_final, final_names, dropped
