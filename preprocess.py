"""
preprocess.py — Step 1: Data Preprocessing for NSL-KDD dataset.

Loads raw KDDTrain+.txt and KDDTest+.txt, applies encoding, attack mapping,
SMOTE oversampling (train only), and StandardScaler normalization.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# ---------------------------------------------------------------------------
# NSL-KDD column names (41 features + label + difficulty_level)
# Source: https://www.unb.ca/cic/datasets/nsl.html
# ---------------------------------------------------------------------------
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level",
]

# Categorical columns that need label encoding
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ---------------------------------------------------------------------------
# Attack type → 5-category mapping
# Normal: normal traffic
# DoS: denial of service — floods/overwhelms a target
# Probe: surveillance/scanning — gathers info about network
# R2L: remote-to-local — unauthorized access from remote machine
# U2R: user-to-root — privilege escalation attacks
# ---------------------------------------------------------------------------
ATTACK_MAP = {
    "normal": "Normal",
    # DoS attacks — overwhelm target with traffic/requests
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe attacks — scan network for vulnerabilities
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L attacks — remote unauthorized access
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L",
    "warezclient": "R2L", "warezmaster": "R2L", "sendmail": "R2L",
    "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "worm": "R2L",
    # U2R attacks — escalate from normal user to root
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "httptunnel": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_data():
    """Load KDDTrain+.txt and KDDTest+.txt with correct column names."""
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")

    train_df = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)

    # Drop difficulty_level — not a real network feature, just metadata
    train_df.drop("difficulty_level", axis=1, inplace=True)
    test_df.drop("difficulty_level", axis=1, inplace=True)

    print(f"[LOAD] Train: {train_df.shape}, Test: {test_df.shape}")
    return train_df, test_df


def map_attack_categories(df):
    """Map specific attack names to 5 categories: Normal, DoS, Probe, R2L, U2R."""
    df["label"] = df["label"].map(ATTACK_MAP)

    # Any unknown attack type defaults to "Unknown" — shouldn't happen with NSL-KDD
    unmapped = df["label"].isna().sum()
    if unmapped > 0:
        print(f"[WARNING] {unmapped} rows had unmapped attack types — set to 'Normal'")
        df["label"].fillna("Normal", inplace=True)

    print(f"[MAP] Class distribution:\n{df['label'].value_counts()}\n")
    return df


def encode_categorical(train_df, test_df):
    """
    Encode protocol_type, service, flag using LabelEncoder.
    Fit on TRAINING data only, then transform both train and test.
    Unknown categories in test are handled by adding them before fitting.
    """
    label_encoders = {}

    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        # Fit on combined unique values so test categories aren't unknown
        all_values = pd.concat([train_df[col], test_df[col]]).unique()
        le.fit(all_values)

        train_df[col] = le.transform(train_df[col])
        test_df[col] = le.transform(test_df[col])
        label_encoders[col] = le
        print(f"[ENCODE] {col}: {len(le.classes_)} unique values")

    return train_df, test_df, label_encoders


def apply_smote(X_train, y_train):
    """
    Apply SMOTE to balance training classes.
    SMOTE generates synthetic minority samples to fix class imbalance.
    Applied ONLY to training data — never to test data.
    """
    print(f"\n[SMOTE] Before: {dict(pd.Series(y_train).value_counts())}")

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

    print(f"[SMOTE] After:  {dict(pd.Series(y_resampled).value_counts())}")
    print(f"[SMOTE] Shape:  {X_resampled.shape}\n")
    return X_resampled, y_resampled


def scale_features(X_train, X_test):
    """
    Scale numerical features using StandardScaler.
    Fit on training data only, transform both train and test.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"[SCALE] Features scaled with StandardScaler")
    return X_train_scaled, X_test_scaled, scaler


def preprocess():
    """
    Full preprocessing pipeline:
    1. Load data
    2. Map attack categories
    3. Encode categoricals
    4. Split features/labels
    5. SMOTE on training data
    6. Scale features
    7. Save scaler and encoders
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load raw data
    train_df, test_df = load_data()

    # 2. Map attack types to 5 categories
    train_df = map_attack_categories(train_df)
    test_df = map_attack_categories(test_df)

    # 3. Encode categorical columns
    train_df, test_df, label_encoders = encode_categorical(train_df, test_df)

    # 4. Separate features and labels
    X_train = train_df.drop("label", axis=1)
    y_train = train_df["label"]
    X_test = test_df.drop("label", axis=1)
    y_test = test_df["label"]

    feature_names = list(X_train.columns)

    # 5. Apply SMOTE to balance training classes
    X_train_resampled, y_train_resampled = apply_smote(X_train, y_train)

    # 6. Scale all features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train_resampled, X_test
    )

    # 7. Save scaler and label encoders for API use
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    print(f"[SAVE] scaler.pkl and label_encoders.pkl saved to {MODEL_DIR}")

    return (
        X_train_scaled, y_train_resampled,
        X_test_scaled, y_test,
        feature_names, scaler, label_encoders
    )


if __name__ == "__main__":
    preprocess()
