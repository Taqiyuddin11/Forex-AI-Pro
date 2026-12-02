from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from .features import FEATURES, build_features, make_learning_frame

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "eurusd_model.joblib"

def train_models(data: pd.DataFrame) -> dict:
    frame = make_learning_frame(data)
    if len(frame) < 150:
        raise ValueError("Data terlalu sedikit. Unduh setidaknya 1 tahun data harian.")

    X = frame[FEATURES]
    y = frame["target"].astype(int)

    train_end = int(len(frame) * 0.70)
    validation_end = int(len(frame) * 0.80)
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:validation_end], y.iloc[train_end:validation_end]
    X_test, y_test = X.iloc[validation_end:], y.iloc[validation_end:]

    if y_train.nunique() < 2 or y_val.nunique() < 2:
        raise ValueError("Kelas data training/validasi tidak lengkap. Coba periode data lain.")

    candidates = {
        "Random Forest": RandomForestClassifier(
            n_estimators=350, max_depth=7, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85,
            reg_lambda=2, objective="binary:logistic",
            eval_metric="logloss", random_state=42, n_jobs=4
        ),
    }

    validation_auc = {}
    for name, candidate in candidates.items():
        candidate.fit(X_train, y_train)
        val_prob = candidate.predict_proba(X_val)[:, 1]
        try:
            validation_auc[name] = roc_auc_score(y_val, val_prob)
        except ValueError:
            validation_auc[name] = 0.5

    # Choose using validation data only; keep the final test set untouched until evaluation.
    best_name = max(validation_auc, key=validation_auc.get)
    best_model = candidates[best_name]
    X_trainval = X.iloc[:validation_end]
    y_trainval = y.iloc[:validation_end]
    best_model.fit(X_trainval, y_trainval)

    test_prob = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    try:
        test_auc = roc_auc_score(y_test, test_prob)
    except ValueError:
        test_auc = float("nan")

    test_metrics = {
        "accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "auc": test_auc,
        "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
        "test_dates": [str(X_test.index[0].date()), str(X_test.index[-1].date())],
        "test_size": len(X_test),
    }
    results = {
        name: {"validation_auc": validation_auc[name], "selected": name == best_name}
        for name in candidates
    }
    results[best_name].update(test_metrics)
    fitted = best_model

    bundle = {
        "model": fitted,
        "model_name": best_name,
        "features": FEATURES,
        "metrics": results[best_name],
        "all_metrics": results,
        "validation_auc": validation_auc,
        "trained_until": str(data.index[-1].date()),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    return bundle

def load_saved_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

def predict_latest(data: pd.DataFrame, bundle: dict) -> dict:
    feature_frame = build_features(data).dropna(subset=FEATURES)
    if feature_frame.empty:
        raise ValueError("Belum cukup data untuk membuat prediksi.")
    latest = feature_frame.iloc[[-1]][FEATURES]
    probability_up = float(bundle["model"].predict_proba(latest)[0, 1])
    if probability_up >= 0.55:
        signal = "BULLISH"
    elif probability_up <= 0.45:
        signal = "BEARISH"
    else:
        signal = "SIDEWAYS"
    return {
        "date": str(feature_frame.index[-1].date()),
        "close": float(feature_frame.iloc[-1]["close"]),
        "probability_up": probability_up,
        "probability_down": 1 - probability_up,
        "signal": signal,
        "model_name": bundle["model_name"],
    }
