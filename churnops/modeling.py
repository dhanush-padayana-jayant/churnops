"""Pipelines, training with cross-validation, cost-based threshold choice and a run registry."""
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, FEATURES, NUMERIC, TARGET

# Illustrative business costs: a lost customer costs far more than a retention offer.
COST_FN = 400.0   # churner we failed to flag
COST_FP = 100.0   # non-churner we offered a discount to


def preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def candidates(seed):
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=10, n_jobs=-1,
                                                random_state=seed),
        "gradient_boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06,
                                                            max_iter=250, random_state=seed),
    }


def make_pipeline(estimator):
    return Pipeline([("prep", preprocessor()), ("model", estimator)])


def expected_cost(y, proba, threshold):
    flag = proba >= threshold
    fn = ((~flag) & (y == 1)).sum()
    fp = (flag & (y == 0)).sum()
    return float(fn * COST_FN + fp * COST_FP)


def best_threshold(y, proba):
    grid = np.linspace(0.02, 0.9, 89)
    costs = [expected_cost(y, proba, t) for t in grid]
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def split(df, seed, test_size=0.2, val_size=0.2):
    """Train / validation / test. Validation picks the threshold; test is touched once."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(train_val, test_size=val_size, stratify=train_val[TARGET],
                                  random_state=seed)
    return train, val, test


def train(df, seed=42, registry="runs"):
    train_df, val_df, test_df = split(df, seed)
    Xtr, ytr = train_df[FEATURES], train_df[TARGET].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    cv_results = {}
    for name, est in candidates(seed).items():
        s = cross_val_score(make_pipeline(est), Xtr, ytr, cv=cv, scoring="roc_auc")
        cv_results[name] = {"cv_auc_mean": round(float(s.mean()), 4), "cv_auc_std": round(float(s.std()), 4)}
        print(f"  {name:20s} CV AUC {s.mean():.4f} +/- {s.std():.4f}")
    best = max(cv_results, key=lambda k: cv_results[k]["cv_auc_mean"])

    # calibrate probabilities on the training folds, then choose the threshold on validation
    model = CalibratedClassifierCV(make_pipeline(candidates(seed)[best]), method="isotonic", cv=3)
    model.fit(Xtr, ytr)
    val_p = model.predict_proba(val_df[FEATURES])[:, 1]
    thr, val_cost = best_threshold(val_df[TARGET].to_numpy(), val_p)

    y_te = test_df[TARGET].to_numpy()
    te_p = model.predict_proba(test_df[FEATURES])[:, 1]
    flag = te_p >= thr
    tp = int((flag & (y_te == 1)).sum()); fp = int((flag & (y_te == 0)).sum())
    fn = int((~flag & (y_te == 1)).sum())
    n = len(y_te)
    metrics = {
        "best_model": best, "threshold": round(thr, 3),
        "test_auc": round(float(roc_auc_score(y_te, te_p)), 4),
        "test_average_precision": round(float(average_precision_score(y_te, te_p)), 4),
        "test_precision": round(tp / max(tp + fp, 1), 4), "test_recall": round(tp / max(tp + fn, 1), 4),
        "test_cost_at_threshold": expected_cost(y_te, te_p, thr),
        "test_cost_flag_nobody": expected_cost(y_te, te_p, 1.01),
        "test_cost_flag_everybody": expected_cost(y_te, te_p, 0.0),
        "churn_rate_test": round(float(y_te.mean()), 4), "n_test": n,
    }
    run = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed, "n_rows": len(df),
           "cv": cv_results, "metrics": metrics, "costs": {"false_negative": COST_FN, "false_positive": COST_FP}}
    Path(registry).mkdir(exist_ok=True)
    (Path(registry) / f"run_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(run, indent=2))
    return model, metrics, run, (train_df, val_df, test_df, te_p)


def save(model, metrics, reference_df, path="model.joblib"):
    joblib.dump({"model": model, "threshold": metrics["threshold"], "features": FEATURES,
                 "metrics": metrics, "reference": reference_df[FEATURES].sample(
                     min(5000, len(reference_df)), random_state=0)}, path)


def load(path="model.joblib"):
    return joblib.load(path)
