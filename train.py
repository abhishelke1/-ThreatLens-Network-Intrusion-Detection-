"""
train.py — Step 3: Model Training for ThreatLens.

Trains 3 models (Random Forest, XGBoost, Isolation Forest),
evaluates with 5-fold CV, saves best model and metrics.
Run this script to execute the full pipeline: preprocess → features → train.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)
from sklearn.preprocessing import LabelBinarizer
from xgboost import XGBClassifier
import joblib

from preprocess import preprocess
from feature_engineering import engineer_features

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Category order for consistent encoding
CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


def encode_labels(y_train, y_test):
    """Convert string labels to integers for model training."""
    cat_to_int = {cat: i for i, cat in enumerate(CATEGORIES)}
    y_train_enc = np.array([cat_to_int[label] for label in y_train])
    y_test_enc = np.array([cat_to_int[label] for label in y_test])
    return y_train_enc, y_test_enc, cat_to_int


def evaluate_model(model, X_test, y_test, model_name):
    """
    Evaluate model on test set with full metrics.
    Returns dict of metrics including confusion matrix.
    """
    y_pred = model.predict(X_test)

    # Confidence scores
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)
    else:
        y_proba = None

    acc = accuracy_score(y_test, y_pred)

    # Use weighted average — accounts for class imbalance in evaluation
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # ROC-AUC: one-vs-rest for multiclass
    if y_proba is not None:
        lb = LabelBinarizer()
        lb.fit(range(len(CATEGORIES)))
        y_test_bin = lb.transform(y_test)
        try:
            roc = roc_auc_score(y_test_bin, y_proba, multi_class="ovr", average="weighted")
        except ValueError:
            roc = 0.0
    else:
        roc = 0.0

    cm = confusion_matrix(y_test, y_pred).tolist()

    # Per-class metrics for identifying weak spots
    report = classification_report(
        y_test, y_pred,
        target_names=CATEGORIES,
        output_dict=True,
        zero_division=0,
    )

    # FALSE POSITIVE ANALYSIS
    # A false positive means flagging normal traffic as an attack.
    # This is critical in production — too many FPs erode analyst trust.
    # We track FP rate specifically for "Normal" class predictions.
    normal_idx = CATEGORIES.index("Normal")
    fp_count = sum(cm[i][normal_idx] for i in range(len(CATEGORIES)) if i != normal_idx)
    total_non_normal = sum(1 for y in y_test if y != normal_idx)
    fp_rate = fp_count / max(total_non_normal, 1)

    print(f"\n{'='*60}")
    print(f"  {model_name} — Test Set Results")
    print(f"{'='*60}")
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  Precision:  {prec:.4f}")
    print(f"  Recall:     {rec:.4f}")
    print(f"  F1-Score:   {f1:.4f}")
    print(f"  ROC-AUC:    {roc:.4f}")
    print(f"  FP Rate:    {fp_rate:.4f}  << lower is better for minimising false alarms")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES, zero_division=0))

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc, 4),
        "false_positive_rate": round(fp_rate, 4),
        "confusion_matrix": cm,
        "per_class": {
            cat: {
                "precision": round(report[cat]["precision"], 4),
                "recall": round(report[cat]["recall"], 4),
                "f1_score": round(report[cat]["f1-score"], 4),
                "support": int(report[cat]["support"]),
            }
            for cat in CATEGORIES if cat in report
        },
    }


def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Train Random Forest with 5-fold stratified cross-validation.
    class_weight='balanced' penalises misclassifying minority classes,
    which helps reduce false positives on rare attack types.
    """
    print("\n[RF] Training Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        class_weight="balanced",  # Reduces FPs by weighting minority classes
        random_state=42,
        n_jobs=-1,
    )

    # 5-fold stratified cross-validation on training data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        rf, X_train, y_train, cv=cv,
        scoring=["accuracy", "f1_weighted"],
        return_train_score=False,
    )
    print(f"[RF] 5-Fold CV Accuracy:  {cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}")
    print(f"[RF] 5-Fold CV F1:        {cv_results['test_f1_weighted'].mean():.4f} ± {cv_results['test_f1_weighted'].std():.4f}")

    # Fit on full training set
    rf.fit(X_train, y_train)
    metrics = evaluate_model(rf, X_test, y_test, "Random Forest")
    metrics["cv_accuracy"] = round(cv_results["test_accuracy"].mean(), 4)
    metrics["cv_f1"] = round(cv_results["test_f1_weighted"].mean(), 4)

    return rf, metrics


def train_xgboost(X_train, y_train, X_test, y_test):
    """
    Train XGBoost with 5-fold stratified cross-validation.
    XGBoost handles class imbalance well and typically gives strong results.
    """
    print("\n[XGB] Training XGBoost...")

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(CATEGORIES),
        eval_metric="mlogloss",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_results = cross_validate(
        xgb, X_train, y_train, cv=cv,
        scoring=["accuracy", "f1_weighted"],
        return_train_score=False,
    )
    print(f"[XGB] 5-Fold CV Accuracy: {cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}")
    print(f"[XGB] 5-Fold CV F1:       {cv_results['test_f1_weighted'].mean():.4f} ± {cv_results['test_f1_weighted'].std():.4f}")

    # Fit on full training set
    xgb.fit(X_train, y_train)
    metrics = evaluate_model(xgb, X_test, y_test, "XGBoost")
    metrics["cv_accuracy"] = round(cv_results["test_accuracy"].mean(), 4)
    metrics["cv_f1"] = round(cv_results["test_f1_weighted"].mean(), 4)

    return xgb, metrics


def train_isolation_forest(X_train, y_train, X_test, y_test):
    """
    Train Isolation Forest — an unsupervised anomaly detector.
    No cross-validation since it's unsupervised. We evaluate by
    treating its anomaly scores as binary (normal vs. anomaly)
    and then mapping to our 5 categories using a threshold approach.

    Note: Isolation Forest is inherently binary (normal/anomaly),
    so multiclass metrics are less meaningful here. We include it
    for comparison but RF/XGBoost will outperform on 5-class task.
    """
    print("\n[IF] Training Isolation Forest...")

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.3,  # ~30% of training data is attacks
        random_state=42,
        n_jobs=-1,
    )

    iso.fit(X_train)

    # Isolation Forest returns -1 (anomaly) or 1 (normal)
    raw_preds = iso.predict(X_test)

    # Map: 1 → Normal (0), -1 → DoS (1) as most common attack
    # This is a simplification — IF can't distinguish attack types
    y_pred_mapped = np.where(raw_preds == 1, 0, 1)

    acc = accuracy_score(y_test, y_pred_mapped)

    # Binary evaluation: Normal vs. Attack
    y_test_binary = np.where(y_test == 0, 0, 1)
    y_pred_binary = y_pred_mapped

    prec = precision_score(y_test_binary, y_pred_binary, zero_division=0)
    rec = recall_score(y_test_binary, y_pred_binary, zero_division=0)
    f1 = f1_score(y_test_binary, y_pred_binary, zero_division=0)

    print(f"\n{'='*60}")
    print(f"  Isolation Forest — Test Set Results (Binary)")
    print(f"{'='*60}")
    print(f"  Binary Accuracy:   {acc:.4f}")
    print(f"  Binary Precision:  {prec:.4f}")
    print(f"  Binary Recall:     {rec:.4f}")
    print(f"  Binary F1:         {f1:.4f}")
    print(f"  Note: IF only detects anomalies, can't classify attack types")
    print(f"{'='*60}")

    metrics = {
        "model_name": "Isolation Forest",
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": 0.0,
        "false_positive_rate": 0.0,
        "note": "Binary anomaly detector — cannot classify specific attack types",
    }

    return iso, metrics


def get_feature_importance(model, feature_names, top_n=10):
    """Extract top N most important features from the model."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        return [
            {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
            for i in indices
        ]
    return []


def main():
    """
    Full pipeline: preprocess → feature engineering → train → evaluate → save.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # -----------------------------------------------------------------------
    # STEP 1: Preprocess data
    # -----------------------------------------------------------------------
    print("=" * 60)
    print("  STEP 1: Data Preprocessing")
    print("=" * 60)
    (
        X_train, y_train,
        X_test, y_test,
        feature_names, scaler, label_encoders,
    ) = preprocess()

    # -----------------------------------------------------------------------
    # STEP 2: Feature Engineering
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 2: Feature Engineering")
    print("=" * 60)
    X_train, X_test, feature_names, dropped_features = engineer_features(
        X_train, X_test, feature_names
    )

    # -----------------------------------------------------------------------
    # STEP 3: Encode labels & Train Models
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  STEP 3: Model Training")
    print("=" * 60)
    y_train_enc, y_test_enc, cat_to_int = encode_labels(y_train, y_test)

    # Train all 3 models
    rf_model, rf_metrics = train_random_forest(X_train, y_train_enc, X_test, y_test_enc)
    xgb_model, xgb_metrics = train_xgboost(X_train, y_train_enc, X_test, y_test_enc)
    iso_model, iso_metrics = train_isolation_forest(X_train, y_train_enc, X_test, y_test_enc)

    # -----------------------------------------------------------------------
    # SELECT BEST MODEL (by F1 score — balances precision and recall)
    # We prioritise low false positives, so precision matters.
    # F1 captures both precision and recall.
    # -----------------------------------------------------------------------
    supervised_models = {
        "Random Forest": (rf_model, rf_metrics),
        "XGBoost": (xgb_model, xgb_metrics),
    }

    best_name = max(supervised_models, key=lambda k: supervised_models[k][1]["f1_score"])
    best_model, best_metrics = supervised_models[best_name]

    print(f"\n[BEST] Best model: {best_name} (F1={best_metrics['f1_score']:.4f})")

    # Save best model
    joblib.dump(best_model, os.path.join(MODEL_DIR, "threat_model.pkl"))
    print(f"[SAVE] Best model saved as threat_model.pkl")

    # Save feature names and category mapping for API use
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.pkl"))
    joblib.dump(cat_to_int, os.path.join(MODEL_DIR, "cat_to_int.pkl"))
    joblib.dump(dropped_features, os.path.join(MODEL_DIR, "dropped_features.pkl"))

    # Feature importance from best model
    feat_importance = get_feature_importance(best_model, feature_names)

    # -----------------------------------------------------------------------
    # SAVE METRICS to metrics.json for API and dashboard
    # -----------------------------------------------------------------------
    all_metrics = {
        "best_model": best_name,
        "categories": CATEGORIES,
        "feature_importance": feat_importance,
        "dropped_features": dropped_features,
        "models": {
            "random_forest": rf_metrics,
            "xgboost": xgb_metrics,
            "isolation_forest": iso_metrics,
        },
    }

    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"[SAVE] Metrics saved to {metrics_path}")

    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"  Best Model: {best_name}")
    print(f"  Files saved in: {MODEL_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
