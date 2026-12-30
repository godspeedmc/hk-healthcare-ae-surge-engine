"""Dual-head multi-horizon (+6h / +24h) LightGBM vs XGBoost surge forecasting pipeline.

Benchmarks:
- Naive Persistence / Seasonal Baseline
- LightGBM (LGBMClassifier / LGBMRegressor)
- XGBoost (XGBClassifier / XGBRegressor)

Evaluates under strict 5-fold chronological TimeSeriesSplit CV plus a 24h-embargoed
chronological holdout split:
- Classifiers (>3h & >6h at +6h and +24h): PR-AUC, ROC-AUC, Brier Score, Recall@Top-20%
- Regressors (expected wait hours at +6h and +24h): MAE, RMSE, R², P90 Underestimation Rate
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit

from hk_ae_surge.config import ProjectPaths
from hk_ae_surge.ml.features import (
    CLASSIFICATION_TARGETS,
    REGRESSION_TARGETS,
    chronological_train_test_split,
    prepare_feature_frame,
)


@dataclass
class TrainingSummary:
    n_train_rows: int
    n_holdout_rows: int
    feature_count: int
    classification_benchmarks: dict[str, dict[str, dict[str, float]]]
    regression_benchmarks: dict[str, dict[str, dict[str, float]]]
    best_models: dict[str, str]
    artifacts_dir: str


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_prob))


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float(np.mean(y_true))
    return float(average_precision_score(y_true, y_prob))


def _recall_at_top_k(y_true: np.ndarray, y_prob: np.ndarray, top_frac: float = 0.20) -> float:
    positives = float(np.sum(y_true))
    if positives <= 0:
        return 0.0
    k = max(1, int(len(y_true) * top_frac))
    top_idx = np.argsort(y_prob)[::-1][:k]
    return float(np.sum(y_true[top_idx]) / positives)


def _classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    probs = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": round(_safe_pr_auc(y_true, probs), 4),
        "roc_auc": round(_safe_roc_auc(y_true, probs), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "recall_top20": round(_recall_at_top_k(y_true, probs, 0.20), 4),
        "positive_rate": round(float(np.mean(y_true)), 4),
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    p90_thresh = float(np.quantile(y_true, 0.90))
    severe_mask = y_true >= p90_thresh
    underest = (
        float(np.mean((y_true[severe_mask] - y_pred[severe_mask]) > 0.75))
        if np.any(severe_mask)
        else 0.0
    )
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "p90_underestimation_rate": round(underest, 4),
    }


def _naive_prob_prediction(df_slice: pd.DataFrame, target: str) -> np.ndarray:
    """Logistic probability derived purely from current wait vs threshold (no ML)."""
    threshold = 6.0 if "6h_" in target else 3.0
    current = df_slice["t45p95_hours"].to_numpy(dtype=float)
    median = df_slice["rolling_14d_median_wait_h"].to_numpy(dtype=float)
    blended = 0.65 * current + 0.35 * median
    return 1.0 / (1.0 + np.exp(-1.15 * (blended - threshold)))


def _naive_wait_prediction(df_slice: pd.DataFrame, target: str) -> np.ndarray:
    current = df_slice["t45p95_hours"].to_numpy(dtype=float)
    median = df_slice["rolling_14d_median_wait_h"].to_numpy(dtype=float)
    return 0.60 * current + 0.40 * median if target == "target_wait_6h" else 0.35 * current + 0.65 * median


def _make_lgb_classifier(pos_weight: float, fast_mode: bool = False) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=120 if fast_mode else 260,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        scale_pos_weight=min(6.0, max(1.0, pos_weight)),
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _make_xgb_classifier(pos_weight: float, fast_mode: bool = False) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=120 if fast_mode else 260,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=min(6.0, max(1.0, pos_weight)),
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )


def _make_lgb_regressor(fast_mode: bool = False) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=140 if fast_mode else 280,
        learning_rate=0.05,
        num_leaves=31,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _make_xgb_regressor(fast_mode: bool = False) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        n_estimators=140 if fast_mode else 280,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )


def _run_cv_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    fast_mode: bool = False,
) -> dict[str, float]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    brier_scores: list[float] = []
    for tr_idx, val_idx in tscv.split(X_train):
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
            continue
        pos_w = float((len(y_tr) - np.sum(y_tr)) / max(1.0, np.sum(y_tr)))
        clf: Any = (
            _make_lgb_classifier(pos_w, fast_mode=fast_mode)
            if model_name == "lightgbm"
            else _make_xgb_classifier(pos_w, fast_mode=fast_mode)
        )
        clf.fit(X_train[tr_idx], y_tr)
        prob = np.asarray(clf.predict_proba(X_train[val_idx])[:, 1], dtype=float)
        pr_scores.append(_safe_pr_auc(y_val, prob))
        roc_scores.append(_safe_roc_auc(y_val, prob))
        brier_scores.append(float(brier_score_loss(y_val, np.clip(prob, 1e-6, 1 - 1e-6))))
    return {
        "cv_pr_auc": round(float(np.mean(pr_scores)) if pr_scores else 0.0, 4),
        "cv_roc_auc": round(float(np.mean(roc_scores)) if roc_scores else 0.5, 4),
        "cv_brier": round(float(np.mean(brier_scores)) if brier_scores else 0.25, 4),
    }


def _run_cv_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    fast_mode: bool = False,
) -> dict[str, float]:
    tscv = TimeSeriesSplit(n_splits=n_splits)
    mae_scores: list[float] = []
    rmse_scores: list[float] = []
    for tr_idx, val_idx in tscv.split(X_train):
        reg: Any = (
            _make_lgb_regressor(fast_mode=fast_mode)
            if model_name == "lightgbm"
            else _make_xgb_regressor(fast_mode=fast_mode)
        )
        reg.fit(X_train[tr_idx], y_train[tr_idx])
        pred = np.asarray(reg.predict(X_train[val_idx]), dtype=float)
        mae_scores.append(float(mean_absolute_error(y_train[val_idx], pred)))
        rmse_scores.append(float(root_mean_squared_error(y_train[val_idx], pred)))
    return {
        "cv_mae": round(float(np.mean(mae_scores)), 4),
        "cv_rmse": round(float(np.mean(rmse_scores)), 4),
    }


def train_surge_models(
    gold_df: pd.DataFrame,
    paths: ProjectPaths,
    n_cv_splits: int = 5,
    fast_mode: bool = False,
) -> TrainingSummary:
    """Train and benchmark dual-head surge classifiers and wait-time regressors."""
    paths.ensure_dirs()
    # Keep rows where all +24h targets are observed
    supervised = gold_df.dropna(subset=["target_wait_6h", "target_wait_24h"]).copy()
    encoded = prepare_feature_frame(supervised)
    df = encoded.df
    feature_cols = encoded.feature_cols

    train_mask, test_mask = chronological_train_test_split(df, holdout_fraction=0.20, embargo_steps=48)
    X_train = df.loc[train_mask, feature_cols].to_numpy(dtype=float)
    X_test = df.loc[test_mask, feature_cols].to_numpy(dtype=float)
    df_test = df.loc[test_mask]

    clf_benchmarks: dict[str, dict[str, dict[str, float]]] = {}
    reg_benchmarks: dict[str, dict[str, dict[str, float]]] = {}
    best_models: dict[str, str] = {}
    saved_models: dict[str, Any] = {}

    # 1. Classification Heads (>3h and >6h at +6h and +24h)
    for target in CLASSIFICATION_TARGETS:
        y_train = df.loc[train_mask, target].to_numpy(dtype=int)
        y_test = df.loc[test_mask, target].to_numpy(dtype=int)
        pos_w = float((len(y_train) - np.sum(y_train)) / max(1.0, np.sum(y_train)))

        naive_prob = _naive_prob_prediction(df_test, target)
        naive_m = _classification_metrics(y_test, naive_prob)

        target_results: dict[str, dict[str, float]] = {"naive_baseline": naive_m}
        fitted: dict[str, Any] = {}

        for model_name in ("lightgbm", "xgboost"):
            cv_m = _run_cv_classifier(X_train, y_train, model_name, n_splits=n_cv_splits, fast_mode=fast_mode)
            if len(np.unique(y_train)) < 2:
                prob = np.full(len(y_test), float(np.mean(y_train)))
                model_obj: Any = None
            else:
                model_obj = (
                    _make_lgb_classifier(pos_w, fast_mode=fast_mode)
                    if model_name == "lightgbm"
                    else _make_xgb_classifier(pos_w, fast_mode=fast_mode)
                )
                model_obj.fit(X_train, y_train)
                prob = np.asarray(model_obj.predict_proba(X_test)[:, 1], dtype=float)
            holdout_m = _classification_metrics(y_test, prob)
            target_results[model_name] = {**holdout_m, **cv_m}
            fitted[model_name] = model_obj

        winner = (
            "lightgbm"
            if target_results["lightgbm"]["pr_auc"] >= target_results["xgboost"]["pr_auc"]
            else "xgboost"
        )
        best_models[target] = winner
        clf_benchmarks[target] = target_results
        saved_models[target] = fitted[winner]

    # 2. Regression Heads (expected wait hours at +6h and +24h)
    for target in REGRESSION_TARGETS:
        y_train_reg = df.loc[train_mask, target].to_numpy(dtype=float)
        y_test_reg = df.loc[test_mask, target].to_numpy(dtype=float)

        naive_pred = _naive_wait_prediction(df_test, target)
        target_reg_results: dict[str, dict[str, float]] = {
            "naive_baseline": _regression_metrics(y_test_reg, naive_pred)
        }
        fitted_reg: dict[str, Any] = {}

        for model_name in ("lightgbm", "xgboost"):
            cv_m = _run_cv_regressor(X_train, y_train_reg, model_name, n_splits=n_cv_splits, fast_mode=fast_mode)
            reg_obj: Any = (
                _make_lgb_regressor(fast_mode=fast_mode)
                if model_name == "lightgbm"
                else _make_xgb_regressor(fast_mode=fast_mode)
            )
            reg_obj.fit(X_train, y_train_reg)
            pred = np.clip(np.asarray(reg_obj.predict(X_test), dtype=float), 0.25, 12.0)
            holdout_m = _regression_metrics(y_test_reg, pred)
            target_reg_results[model_name] = {**holdout_m, **cv_m}
            fitted_reg[model_name] = reg_obj

        winner = (
            "lightgbm"
            if target_reg_results["lightgbm"]["mae"] <= target_reg_results["xgboost"]["mae"]
            else "xgboost"
        )
        best_models[target] = winner
        reg_benchmarks[target] = target_reg_results
        saved_models[target] = fitted_reg[winner]

    # 3. Persist bundle + metrics JSON
    n_train_rows = int(np.sum(train_mask))
    n_holdout_rows = int(np.sum(test_mask))
    bundle = {
        "models": saved_models,
        "feature_cols": feature_cols,
        "hospital_vocab": encoded.hospital_vocab,
        "cluster_vocab": encoded.cluster_vocab,
        "best_models": best_models,
    }
    joblib.dump(bundle, paths.models_dir / "surge_models.joblib")

    metrics_payload: dict[str, Any] = {
        "n_train_rows": n_train_rows,
        "n_holdout_rows": n_holdout_rows,
        "feature_count": len(feature_cols),
        "best_models": best_models,
        "classification_benchmarks": clf_benchmarks,
        "regression_benchmarks": reg_benchmarks,
    }
    (paths.models_dir / "benchmark_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    return TrainingSummary(
        n_train_rows=n_train_rows,
        n_holdout_rows=n_holdout_rows,
        feature_count=len(feature_cols),
        classification_benchmarks=clf_benchmarks,
        regression_benchmarks=reg_benchmarks,
        best_models=best_models,
        artifacts_dir=str(paths.models_dir),
    )


def load_model_bundle(models_dir: Path) -> dict[str, Any]:
    """Load persisted model bundle from disk."""
    loaded: dict[str, Any] = joblib.load(models_dir / "surge_models.joblib")
    return loaded


def predict_horizon_bundle(
    bundle: dict[str, Any],
    df_features: pd.DataFrame,
) -> pd.DataFrame:
    """Run all 6 dual-head models (wait regressors + surge classifiers) on a feature dataframe."""
    encoded = prepare_feature_frame(
        df_features,
        hospital_vocab=bundle["hospital_vocab"],
        cluster_vocab=bundle["cluster_vocab"],
    )
    X = encoded.df[bundle["feature_cols"]].to_numpy(dtype=float)
    models = bundle["models"]

    out = df_features.copy().reset_index(drop=True)
    out["pred_wait_6h"] = np.round(np.clip(models["target_wait_6h"].predict(X), 0.5, 11.0), 2)
    out["pred_wait_24h"] = np.round(np.clip(models["target_wait_24h"].predict(X), 0.5, 11.0), 2)

    for target, col_name in (
        ("target_surge_3h_6h", "prob_surge_3h_6h"),
        ("target_surge_6h_6h", "prob_surge_6h_6h"),
        ("target_surge_3h_24h", "prob_surge_3h_24h"),
        ("target_surge_6h_24h", "prob_surge_6h_24h"),
    ):
        clf = models.get(target)
        if clf is not None:
            out[col_name] = np.round(np.clip(clf.predict_proba(X)[:, 1], 0.0, 1.0), 4)
        else:
            thresh = 6.0 if "6h_" in target else 3.0
            ref_wait = out["pred_wait_6h"] if target.endswith("_6h") else out["pred_wait_24h"]
            out[col_name] = np.round(1.0 / (1.0 + np.exp(-1.2 * (ref_wait - thresh))), 4)

    return out
