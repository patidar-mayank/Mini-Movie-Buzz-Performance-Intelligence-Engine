"""
Classical ML: Classify movies as High Buzz vs Low Buzz.

Prediction point: BEFORE release — only pre-release signals are used as features.
Target: buzz_score (post-release composite) → buzz_label (High/Low).

Leakage prevention:
  - imdb_rating, num_votes, popularity, revenue are POST-release outcomes → EXCLUDED from features.
  - buzz_score itself is the basis for the label → EXCLUDED from features.
  - Only pre-release knowable signals are used: genre, language, budget, cast, director,
    release timing, trailer count.
"""
import json
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix
)
from src.config import load_config, get_logger

warnings.filterwarnings("ignore")
log = get_logger(__name__)
cfg = load_config()

MODEL_DIR = Path("data/processed")
MODEL_PATH = MODEL_DIR / "buzz_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

# Pre-release features only
FEATURE_COLS = [
    "release_month",
    "is_holiday_release",
    "genre_count",
    "star_power",
    "budget_tier_encoded",
    "trailer_count",
    "trailer_views_log",
    "language_encoded",
    "primary_genre_encoded",
    "runtime",
]
TARGET_COL = "buzz_label"
CATEGORICAL_COLS = (
    ("budget_tier", "budget_tier_encoded"),
    ("language", "language_encoded"),
    ("primary_genre", "primary_genre_encoded"),
)


def _fit_encoder_map(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    encoder_map = {}
    for col, _ in CATEGORICAL_COLS:
        values = df[col] if col in df else pd.Series("Unknown", index=df.index)
        categories = sorted(values.fillna("Unknown").astype(str).unique())
        encoder_map[col] = {category: index + 1 for index, category in enumerate(categories)}
    return encoder_map


def _encode_features(
    df: pd.DataFrame, encoder_map: dict[str, dict[str, int]]
) -> pd.DataFrame:
    df = df.copy()
    for col, new_col in CATEGORICAL_COLS:
        values = df[col] if col in df else pd.Series("Unknown", index=df.index)
        mapping = encoder_map[col]
        df[new_col] = (
            values.fillna("Unknown")
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype(int)
        )

    runtime = df["runtime"] if "runtime" in df else pd.Series(0, index=df.index)
    trailer_views = df["trailer_views"] if "trailer_views" in df else pd.Series(0, index=df.index)
    df["runtime"] = pd.to_numeric(runtime, errors="coerce").fillna(0)
    df["trailer_views_log"] = np.log1p(
        pd.to_numeric(trailer_views, errors="coerce").fillna(0)
    )
    return df


def prepare_data(
    df: pd.DataFrame, encoder_map: dict[str, dict[str, int]] | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    encoder_map = encoder_map or _fit_encoder_map(df)
    df = _encode_features(df, encoder_map)
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available)
    if missing:
        log.warning("Missing feature columns (will be zeroed): %s", missing)
        for c in missing:
            df[c] = 0
    X = df[FEATURE_COLS].fillna(0)
    y = (df[TARGET_COL] == "High").astype(int) if TARGET_COL in df else pd.Series(index=df.index, dtype=int)
    return X, y


def train(df: pd.DataFrame) -> dict:
    """Train baseline + RF + XGBoost; return metrics dict and save best model."""
    encoder_map = _fit_encoder_map(df)
    X, y = prepare_data(df, encoder_map)
    rs = cfg["ml"]["random_state"]
    ts = cfg["ml"]["test_size"]

    if len(df) < 20:
        log.warning("Dataset too small (%d rows) for reliable ML.", len(df))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ts, random_state=rs, stratify=y if y.sum() > 1 else None
    )

    class_counts = y_train.value_counts().to_dict()
    log.info("Train class distribution: %s", class_counts)

    models = {
        "baseline_majority": DummyClassifier(strategy="most_frequent", random_state=rs),
        "logistic_regression": LogisticRegression(max_iter=500, random_state=rs, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=rs, class_weight="balanced"),
    }

    # Try XGBoost
    try:
        from xgboost import XGBClassifier
        scale_pos = int((y_train == 0).sum()) / max(int((y_train == 1).sum()), 1)
        models["xgboost"] = XGBClassifier(
            n_estimators=100, random_state=rs,
            scale_pos_weight=scale_pos, eval_metric="logloss", verbosity=0,
            tree_method="hist",
        )
    except ImportError:
        log.warning("XGBoost not installed — skipping.")

    results = {}
    best_auc, best_name, best_model = -1, None, None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

        auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        try:
            cv_scores = cross_val_score(model, X, y, cv=StratifiedKFold(3), scoring="roc_auc")
        except Exception as cv_err:
            log.warning("CV failed for %s: %s — using test AUC as fallback", name, cv_err)
            cv_scores = np.array([auc])

        results[name] = {
            "roc_auc": round(auc, 4),
            "cv_auc_mean": round(cv_scores.mean(), 4),
            "cv_auc_std": round(cv_scores.std(), 4),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        log.info("%s — AUC=%.4f  CV=%.4f±%.4f", name, auc, cv_scores.mean(), cv_scores.std())

        if auc > best_auc:
            best_auc, best_name, best_model = auc, name, model

    # Feature importance for best non-dummy model
    importance = {}
    if best_model and hasattr(best_model, "feature_importances_"):
        importance = dict(zip(FEATURE_COLS, best_model.feature_importances_.tolist()))
    elif best_model and hasattr(best_model, "coef_"):
        importance = dict(zip(FEATURE_COLS, best_model.coef_[0].tolist()))

    # Save best model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({
            "model": best_model,
            "feature_cols": FEATURE_COLS,
            "encoder_map": encoder_map,
        }, f)

    metrics = {
        "best_model": best_name,
        "best_auc": best_auc,
        "feature_importance": importance,
        "models": results,
        "feature_cols": FEATURE_COLS,
        "leakage_note": (
            "imdb_rating, num_votes, popularity, revenue excluded — post-release signals. "
            "buzz_score excluded — it is the label basis."
        ),
        "limitations": (
            "Small dataset (~50–100 movies). buzz_label is a proxy target derived from "
            "TMDB popularity/votes, not a true pre-release outcome. "
            "Results should be interpreted directionally, not as production-grade predictions."
        ),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str))
    log.info("Best model: %s (AUC=%.4f) saved to %s", best_name, best_auc, MODEL_PATH)
    return metrics


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(df: pd.DataFrame) -> pd.DataFrame:
    """Score new records. Returns df with buzz_pred and buzz_pred_proba columns."""
    artifact = load_model()
    encoder_map = artifact.get("encoder_map")
    if not isinstance(encoder_map, dict) or not all(
        col in encoder_map for col, _ in CATEGORICAL_COLS
    ):
        raise ValueError(
            "Saved model has no fitted category encoders; rerun pipeline.py to retrain it."
        )
    model = artifact["model"]
    X, _ = prepare_data(df, encoder_map)
    df = df.copy()
    df["buzz_pred"] = model.predict(X)
    df["buzz_pred_proba"] = model.predict_proba(X)[:, 1]
    df["buzz_pred_label"] = df["buzz_pred"].map({1: "High", 0: "Low"})
    return df


def get_shap_values(df: pd.DataFrame):
    """Return SHAP values for explainability (requires shap package)."""
    try:
        import shap
        artifact = load_model()
        model = artifact["model"]
        encoder_map = artifact.get("encoder_map")
        if not isinstance(encoder_map, dict) or not all(
            col in encoder_map for col, _ in CATEGORICAL_COLS
        ):
            raise ValueError(
                "Saved model has no fitted category encoders; rerun pipeline.py to retrain it."
            )
        X, _ = prepare_data(df, encoder_map)
        explainer = shap.TreeExplainer(model) if hasattr(model, "feature_importances_") \
            else shap.LinearExplainer(model, X)
        return explainer.shap_values(X), X
    except Exception as e:
        log.warning("SHAP failed: %s", e)
        return None, None
