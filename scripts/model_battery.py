import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

SCORING = {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy", "f1": "f1",
           "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}
MODEL_NAMES = {"logistic": "logistic regression", "svm": "support vector machine", "gradient_boosting": "gradient boosting",
               "random_forest": "random forest", "stacking": "stacking ensemble"}


def log1p_columns(X, columns=()):
    """log(1 + x) of the given column positions (values below 0 are treated as 0; missing stays missing)."""
    X = np.array(X, dtype=float, copy=True)
    if len(columns):
        cols = list(columns)
        X[:, cols] = np.log1p(np.clip(X[:, cols], 0, None))
    return X


def make_model(name, seed=42, params=None, log_columns=()):
    """Untrained pipeline for one model of the battery; `params` (e.g. from a grid search) are applied on top.
    log_columns: positions of right-skewed features that get log(1 + x) in logistic regression and the SVM
    (the tree models use the values as they are)."""
    def scaled(estimator):                                                # for models that need complete, scaled data
        return Pipeline([("log", FunctionTransformer(log1p_columns, kw_args={"columns": tuple(log_columns)})),
                         ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler()),
                         ("model", estimator)])

    if name == "logistic":
        pipe = scaled(LogisticRegression(class_weight="balanced", max_iter=5000))
    elif name == "svm":
        pipe = scaled(SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed))
    elif name == "gradient_boosting":
        pipe = Pipeline([("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=seed))])
    elif name == "random_forest":
        pipe = Pipeline([("model", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1))])
    else:
        raise ValueError(f"unknown model: {name}")
    if params:
        pipe.set_params(**params)
    return pipe


def grid_search(name, X, y, param_grid, seed=42, n_splits=5, log_columns=(), n_jobs=-1):
    """Grid search of one model on the training data (stratified k-fold CV, best = highest macro F1).
    Returns (best settings, one row per combination with the mean and std of every metric)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(make_model(name, seed, log_columns=log_columns), param_grid, cv=cv, scoring=SCORING, refit="f1_macro", n_jobs=n_jobs)
    search.fit(X, y)
    results = pd.DataFrame(search.cv_results_)
    table = pd.concat([pd.json_normalize(results["params"]),
                       pd.DataFrame({f"{m}_{s}": results[f"{s}_test_{m}"] for m in SCORING for s in ("mean", "std")}),
                       results["rank_test_f1_macro"].rename("rank_f1_macro")], axis=1).sort_values("rank_f1_macro")
    best = dict(search.best_params_)
    print(f"{MODEL_NAMES[name]:24s} best: {best} | macro F1 {table.iloc[0]['f1_macro_mean']:.3f} "
          f"± {table.iloc[0]['f1_macro_std']:.3f}")
    return best, table


def tune_battery(models, X, y, param_grids, model_dir, run_grid_search=True, seed=42, log_columns=(), n_jobs=-1):
    """Best settings of every model: from a grid search, or from model_dir/battery_best_params.json if it exists and
    run_grid_search is False. A model without a saved result is searched anyway."""
    path = os.path.join(model_dir, "battery_best_params.json")
    saved = {}
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
    best = {}
    for name in models:
        if run_grid_search or name not in saved:
            best[name], table = grid_search(name, X, y, param_grids.get(name, {}), seed, log_columns=log_columns, n_jobs=n_jobs)
            table.to_csv(os.path.join(model_dir, f"grid_search_{name}.csv"), index=False)
        else:
            best[name] = saved[name]
            print(f"{MODEL_NAMES[name]:24s} using saved: {best[name]}")
    with open(path, "w") as f:
        json.dump({**saved, **best}, f, indent=1)
    return best


def make_stacking(models, best_params, seed=42, cv_folds=5, log_columns=()):
    """Stacking ensemble: tuned base models -> out-of-fold probabilities -> logistic regression on top."""
    estimators = [(name, make_model(name, seed, best_params.get(name), log_columns)) for name in models]
    return StackingClassifier(estimators=estimators,
                              final_estimator=LogisticRegression(class_weight="balanced", max_iter=5000),
                              cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
                              stack_method="predict_proba", n_jobs=1)


def compare_cv(candidates, X, y, seed=42, n_splits=5, n_jobs=-1):
    """Cross-validated metrics of several untrained models on the same folds (training data only)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for name, model in candidates.items():
        s = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=n_jobs)
        rows.append({"model": MODEL_NAMES.get(name, name), **{f"cv_{m}": s[f"test_{m}"].mean() for m in SCORING},
                     "cv_roc_auc_sd": s["test_roc_auc"].std(), "cv_f1_macro_sd": s["test_f1_macro"].std()})
        print(f"{MODEL_NAMES.get(name, name):24s} AUC {rows[-1]['cv_roc_auc']:.3f} | macro F1 {rows[-1]['cv_f1_macro']:.3f}")
    return pd.DataFrame(rows)


def build_icp_around(model, mondrian_calibration=True):
    """Conformal predictor (margin score) around any classifier with predict_proba, e.g. the stacking ensemble."""
    from nonconformist.base import ClassifierAdapter
    from nonconformist.nc import ClassifierNc, MarginErrFunc
    from icp_utils import IcpClassifierFixed, mondrian, no_condition
    return IcpClassifierFixed(ClassifierNc(ClassifierAdapter(model), MarginErrFunc()),
                              condition=mondrian if mondrian_calibration else no_condition)
