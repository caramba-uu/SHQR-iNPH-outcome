import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABEL_COLS = ["label", "label_change"]
# metrics computed for every grid-search combination (the best is chosen on f1_macro)
SCORING = {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy", "f1": "f1",
           "f1_macro": "f1_macro", "f1_weighted": "f1_weighted"}


# ================================================================ 1. data creation
def load_cleaned(path="data/cleaned_data.csv", meta_path="data/cleaned_data_columns.json"):
    """The cleaned data and its column information (types, feature groups), both written by 1_data_cleaning."""
    df = pd.read_csv(path)
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    print(f"{len(df)} patients | {df.shape[1]} columns")
    return df, meta


def make_label(df, change_col, threshold=5, strict=False):
    """Add the label: 1 if change_col >= threshold (> if strict), else 0; NaN where the change is missing.
    Also adds label_change, a copy of the change the label was made from."""
    out = df.copy()
    change = pd.to_numeric(out[change_col], errors="coerce")
    improved = change > threshold if strict else change >= threshold
    out["label"] = improved.astype(float).where(change.notna())
    out["label_change"] = change
    print(f"label from {change_col} {'>' if strict else '>='} {threshold}: {out['label'].value_counts().to_dict()} "
          f"| share 1: {out['label'].mean():.2f} | no label: {int(change.isna().sum())}")
    return out


def keep_records_with(df, features, verbose=True):
    """Keep only the patients who have a value in EVERY column of `features` (a list, checked together)."""
    features = [features] if isinstance(features, str) else list(features)
    if not features:
        return df.copy()
    unknown = [c for c in features if c not in df.columns]
    if unknown:
        raise KeyError(f"not in df: {unknown}")
    out = df.dropna(subset=features).copy()
    if verbose:
        print(f"kept {len(out)} of {len(df)} records with {features} present")
    return out


def drop_gray_zone(df, gray_zone, change_col="label_change"):
    """Remove patients with low <= change < high, e.g. gray_zone=(5, 10) keeps change < 5 and change >= 10.
    gray_zone=None: nothing removed."""
    if gray_zone is None:
        return df.copy()
    low, high = gray_zone
    out = df[~df[change_col].between(low, high, inclusive="left")].copy()
    print(f"gray zone {low} <= change < {high}: removed {len(df) - len(out)}, kept {len(out)}")
    return out


# A failed test (<test>_fail = 1) only means something next to the test's own value(s): when every value of a test is
# dropped for missingness, its fail flag goes too, and the other way round. The flag "<base>_fail" belongs to
# "<base>_model"; the 10 m walk and the TUG have a second value (steps) under the same flag.
FAIL_FLAG_EXTRA_VALUES = {
    "PREOP_10_m_walking_s_fail": ["PREOP_10m_gait_number_of_steps_model"],
    "PREOP_TUG_in_number_of_seconds_fail": ["PREOP_TUG in number of steps_model"],
}


def fail_flag_values(features):
    """{fail flag: its value features} for every <...>_fail feature in `features` whose values are also features."""
    pairs = {}
    for flag in (c for c in features if c.endswith("_fail")):
        values = [v for v in [flag[:-len("_fail")] + "_model"] + FAIL_FLAG_EXTRA_VALUES.get(flag, []) if v in features]
        if values:
            pairs[flag] = values
    return pairs


def pair_fail_flags(kept, all_features, always_keep=(), verbose=True):
    """Keep tests and their fail flags together: a flag whose values were all dropped is dropped, and the values of a
    dropped flag are dropped. Features in `always_keep` are never dropped. Returns the new list of kept features."""
    kept = list(kept)
    dropped = []
    for flag, values in fail_flag_values(all_features).items():
        values_kept = [v for v in values if v in kept]
        if flag in kept and not values_kept and flag not in always_keep:          # every value gone -> flag goes
            kept.remove(flag)
            dropped.append(f"{flag} (its value{'s' if len(values) > 1 else ''} dropped)")
        elif flag not in kept:                                                     # flag gone -> values go
            for v in values_kept:
                if v not in always_keep:
                    kept.remove(v)
                    dropped.append(f"{v} (its fail flag dropped)")
    if verbose and dropped:
        print("dropped with their test:", "; ".join(dropped))
    return kept


def exclude_features(features, excluded, verbose=True):
    """Remove the features listed in `excluded`, together with the fail flag of a test whose values are all excluded
    (and the values of an excluded fail flag), see pair_fail_flags. Names not among `features` are reported."""
    excluded = list(excluded or [])
    kept = pair_fail_flags([c for c in features if c not in excluded], features, verbose=False)
    if verbose:
        removed = [c for c in features if c not in kept]
        print(f"excluded features: {len(removed)} of {len(features)}" + (f" ({', '.join(removed)})" if removed else ""))
        unknown = [c for c in excluded if c not in features]
        if unknown:
            print("  listed but not a candidate feature (check the spelling):", unknown)
    return kept


def filter_by_missing(df, max_missing, features, always_keep=(), verbose=True, pair_flags=True):
    """Drop the features with more than `max_missing` missing (a fraction: 0.3 = 30%).
    Only columns in `features` can be dropped; features in `always_keep` are never dropped.
    pair_flags=True: a test's fail flag is dropped together with its values (and vice versa), see pair_fail_flags.
    Returns (data without the dropped columns, list of kept features)."""
    if not 0 <= max_missing <= 1:
        raise ValueError("max_missing is a fraction between 0 and 1, e.g. 0.3 for 30%")
    missing = df[features].isna().mean()
    drop = [c for c in features if missing[c] > max_missing and c not in always_keep]
    if verbose:
        print(f"features: kept {len(features) - len(drop)} of {len(features)} (max missing {max_missing:.0%})")
        if drop:
            print((missing[drop].sort_values(ascending=False) * 100).round(1).to_string())
    kept = [c for c in features if c not in drop]
    if pair_flags:
        kept = pair_fail_flags(kept, features, always_keep, verbose)
        drop = [c for c in features if c not in kept]
    if verbose and pair_flags:
        print(f"features used: {len(kept)}")
    return df.drop(columns=drop), kept


def feature_list(meta, columns):
    """All model features: every column in the feature groups that is present in `columns`.
    The groups contain pre-op information only, so no post-op value can become a feature."""
    return [c for cols in meta["feature_groups"].values() for c in cols if c in columns]


def cutoff_table(df, calib=0.1, test=0.2, label_col="label", year_col="operation_year"):
    """Per operation year: labelled patients from that year on, and whether that is enough for calibration + test.
    Use it to choose CUTOFF_YEAR for split_by_year."""
    data = df[df[label_col].notna()]
    per_year = data[year_col].value_counts().sort_index(ascending=False)
    table = pd.DataFrame({"n_labelled": per_year, "n_from_year_on": per_year.cumsum()})
    table["share_from_year_on"] = (table["n_from_year_on"] / len(data)).round(3)
    table["enough"] = table["share_from_year_on"] >= calib + test
    print(table.sort_index().to_string())
    return table


def split_by_year(df, cutoff_year, train=0.7, calib=0.1, test=0.2, label_col="label", year_col="operation_year", seed=42):
    """Train / calibration / test split, so that the model is tested on the most recent patients.

    1. pool = labelled patients operated in cutoff_year or later
    2. test and calibration are drawn from the pool (stratified on the label); their sizes are shares of ALL
       labelled patients, e.g. test = 20% of everyone
    3. train = everyone else (all patients before cutoff_year + the rest of the pool)
    """
    if abs(train + calib + test - 1) > 1e-9:
        raise ValueError("train + calib + test must add up to 1")
    data = df[df[label_col].notna()]
    n_test, n_calib = round(test * len(data)), round(calib * len(data))

    pool = data[data[year_col] >= cutoff_year]
    if len(pool) < n_test + n_calib:
        raise ValueError(f"{len(pool)} labelled patients from {cutoff_year} on, but calibration + test need "
                         f"{n_test + n_calib}; use an earlier cutoff (see cutoff_table)")

    rest, test_df = train_test_split(pool, test_size=n_test, stratify=pool[label_col], random_state=seed)
    if n_calib == len(rest):                                       # the whole rest of the pool is calibration
        calib_df, rest = rest, rest.iloc[:0]
    else:
        rest, calib_df = train_test_split(rest, test_size=n_calib, stratify=rest[label_col], random_state=seed)
    train_df = pd.concat([data.drop(pool.index), rest])

    for name, part in (("train", train_df), ("calibration", calib_df), ("test", test_df)):
        years = part[year_col]
        print(f"{name:12s} n {len(part):5d} ({len(part) / len(data):.0%}) | label 1: {part[label_col].mean():.2f} "
              f"| years {years.min():.0f}-{years.max():.0f}")
    return train_df, calib_df, test_df


def save_splits(data_dir, train_df, calib_df, test_df, features, meta):
    """Save train / calib / test as CSV, the feature list, and the feature groups limited to the kept features."""
    os.makedirs(data_dir, exist_ok=True)
    for name, part in (("train", train_df), ("calib", calib_df), ("test", test_df)):
        part.to_csv(os.path.join(data_dir, f"{name}.csv"), index=False)
    with open(os.path.join(data_dir, "features.json"), "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=1)

    for key in ("feature_groups", "feature_groups_detailed"):
        groups = {g: [c for c in cols if c in features] for g, cols in meta.get(key, {}).items()}
        dropped = [g for g, cols in groups.items() if not cols]
        if dropped:
            print(f"{key}: groups dropped completely: {dropped}")
        with open(os.path.join(data_dir, f"{key}.json"), "w", encoding="utf-8") as f:
            json.dump({g: cols for g, cols in groups.items() if cols}, f, ensure_ascii=False, indent=1)
    print("saved to", data_dir)


class Flow:
    """Patient flow of one analysis. Call add(step, df) after every step, then save(path) to print and save it.
    Once the data has a label, only labelled patients are counted."""

    def __init__(self):
        self.rows = []

    def add(self, step, df):
        n = len(df) if "label" not in df else int(df["label"].notna().sum())
        self.rows.append((step, n))

    def table(self):
        table = pd.DataFrame(self.rows, columns=["step", "patients"])
        table["removed"] = (-table["patients"].diff()).fillna(0).astype(int)
        return table

    def save(self, path):
        table = self.table()
        table.to_csv(path, index=False)
        print(table.to_string(index=False))
        return table


# ================================================================ 2. random forest
def grid_search_rf(train_df, features, label, param_grid, n_splits=5, seed=42, n_jobs=-1):
    """Grid search on the training data only (stratified k-fold CV); the best setting has the highest macro F1.
    Returns (best settings as a dict, one row per combination with the mean and std of every metric)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    forest = RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1)      # 1 core per forest ...
    search = GridSearchCV(forest, param_grid, cv=cv, scoring=SCORING, refit="f1_macro", n_jobs=n_jobs)   # ... n_jobs cores across the grid
    search.fit(train_df[features], train_df[label].astype(int))

    results = pd.DataFrame(search.cv_results_)
    settings = pd.json_normalize(results["params"])
    scores = pd.DataFrame({f"{metric}_{stat}": results[f"{stat}_test_{metric}"]
                           for metric in SCORING for stat in ("mean", "std")})
    table = pd.concat([settings, scores, results["rank_test_f1_macro"].rename("rank_f1_macro")], axis=1)
    table = table.sort_values("rank_f1_macro")

    best = dict(search.best_params_)
    print("best (macro F1):", best, f"| macro F1 {table.iloc[0]['f1_macro_mean']:.3f} ± {table.iloc[0]['f1_macro_std']:.3f}")
    return best, table


def test_metrics(y_true, y_pred, y_prob):
    """The metrics reported for every model. y_prob = predicted probability of class 1 (for the ROC AUC)."""
    return {"roc_auc": roc_auc_score(y_true, y_prob),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro"),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "accuracy": float((y_true == y_pred).mean())}


def baseline_model(train_df, features, label):
    """The bar the forest has to beat: logistic regression on a few features
    (missing values filled with the median, scaled, classes balanced)."""
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(class_weight="balanced"))
    return model.fit(train_df[features], train_df[label].astype(int))


def report(name, y_true, y_pred, y_prob, class_labels):
    """Print the classification report and the main metrics; returns all metrics as a dict."""
    print(f"=== {name}")
    print(classification_report(y_true, y_pred, target_names=class_labels, digits=3))
    m = test_metrics(y_true, y_pred, y_prob)
    print(f"ROC AUC {m['roc_auc']:.3f} | macro F1 {m['f1_macro']:.3f} | balanced accuracy {m['balanced_accuracy']:.3f}\n")
    return m


# ================================================================ 3. conformal prediction
SET_NAMES = {0: "No improvement only", 1: "Improvement only", 2: "both", 3: "empty"}


def cp_summary(p_values, y_true, significance, calib_labels):
    """Prediction sets at `significance` and their error rates, overall and per class.
    Error = the true class is not in the set; it should be at most `significance` (Mondrian ICP: per class too).
    Returns the set code per patient (see SET_NAMES)."""
    from icp_utils import cp_set_labels
    sets = cp_set_labels(p_values > significance)
    covered = p_values[np.arange(len(y_true)), y_true] > significance        # true class in the set?
    single = sets <= 1

    print("prediction sets:", pd.Series(sets).map(SET_NAMES).value_counts().to_dict())
    accuracy = (sets[single] == y_true[single]).mean() if single.any() else float("nan")
    print(f"single-label: {single.mean():.2f} | accuracy of single labels: {accuracy:.2f}")
    print(f"error rate: {1 - covered.mean():.3f} (should be <= {significance})"
          + "".join(f" | class {c}: {1 - covered[y_true == c].mean():.3f}" for c in (0, 1)))

    # with n calibration patients in a class, its p-value can't go below 1 / (n + 1)
    n_min = int(pd.Series(calib_labels).value_counts().min())
    if 1 / (n_min + 1) > significance:
        print(f"NOTE: smallest calibration class has {n_min} patients, so a class can only be ruled out at significance "
              f">= {1 / (n_min + 1):.3f}; at {significance} that class is in every prediction set")
    return sets


def cp_tables(test_df, y_true, p_values, sets, cleaned_df, class_labels):
    """(cp_df, single_df): one row per test patient with the conformal result, and the single-label patients
    joined with all their cleaned data."""
    cp_df = pd.DataFrame({
        "pat_id_export": test_df["pat_id_export"].values,
        "true_label": y_true,
        "true_class": [class_labels[i] for i in y_true],
        "label_change": test_df["label_change"].values,
        "p_no_improvement": p_values[:, 0],
        "p_improvement": p_values[:, 1],
        "prediction_set": [SET_NAMES[s] for s in sets],
    })
    cp_df["single_label"] = sets <= 1
    cp_df["predicted_label"] = np.where(cp_df["single_label"], sets, np.nan)          # only for single labels
    cp_df["correct"] = np.where(cp_df["single_label"], cp_df["predicted_label"] == cp_df["true_label"], np.nan)

    single_df = cp_df[cp_df["single_label"]].merge(cleaned_df, on="pat_id_export", how="left", validate="one_to_one")
    print(f"single labels: {len(single_df)} of {len(cp_df)} test patients")
    if len(single_df):
        print(pd.crosstab(single_df["prediction_set"], single_df["true_class"], margins=True))
    return cp_df, single_df


def plot_cp_plots(y_true, p_values, significance, class_labels, font_size=12, sizes=None, panel_sizes=None,
                  legend_loc=None):
    """Calibration, bubble plot, p-value plot and label distribution in one figure (from the MSP-tracker repository).

    font_size   : base size; every text element is scaled from it (one number controls the whole figure)
    sizes       : override per element for all panels, e.g. {"title": 18, "ticks": 10}
                  elements: suptitle, title, label (axis labels), ticks, legend, text (numbers/labels inside the plots)
    panel_sizes : override per element for one panel, e.g. {"bubble": {"text": 16}, "calibration": {"legend": 9}}
                  panels: calibration, bubble, pvalues, distribution
    legend_loc  : legend position per panel (matplotlib loc), e.g. {"distribution": "upper right"};
                  default: the label distribution's legend at the upper right
    """
    import matplotlib.pyplot as plt
    from pharmbio.cp import metrics, plotting

    base = {"suptitle": 1.6, "title": 1.25, "label": 1.1, "ticks": 0.95, "legend": 0.9, "text": 0.95}   # × font_size
    size = {k: v * font_size for k, v in base.items()}
    size.update(sizes or {})
    panel_sizes = panel_sizes or {}
    legend_loc = {"distribution": "upper right", **(legend_loc or {})}

    with plt.rc_context({"font.size": font_size}):
        fig, axes = plt.subplots(2, 2, figsize=(17, 11))
        plotting.plot_calibration_clf(y_true, p_values, ax=axes[0, 0], labels=class_labels)
        plotting.plot_confusion_matrix_bubbles(metrics.confusion_matrix(y_true, p_values, significance, labels=class_labels),
                                               title=f"Bubble plot (sign={significance})", ax=axes[0, 1])
        plotting.plot_pvalues(y_true, p_values, title="P0-P1 plot", labels=class_labels, ax=axes[1, 0])
        plotting.plot_label_distribution(y_true=y_true, p_values=p_values, ax=axes[1, 1], display_incorrect=True,
                                         title="Label distribution")

    panels = {"calibration": axes[0, 0], "bubble": axes[0, 1], "pvalues": axes[1, 0], "distribution": axes[1, 1]}
    for name, ax in panels.items():
        s = {**size, **panel_sizes.get(name, {})}                    # this panel's sizes
        legend = ax.get_legend()
        if legend is not None and name in legend_loc:                # rebuild the legend at the new position
            handles = legend.legend_handles
            texts = [t.get_text() for t in legend.get_texts()]
            title = legend.get_title().get_text()
            legend = ax.legend(handles, texts, loc=legend_loc[name], title=title or None)
        ax.title.set_fontsize(s["title"])
        ax.xaxis.label.set_fontsize(s["label"])
        ax.yaxis.label.set_fontsize(s["label"])
        ax.tick_params(axis="both", labelsize=s["ticks"])
        if legend is not None:
            for t in legend.get_texts():
                t.set_fontsize(s["legend"])
            if legend.get_title() is not None:
                legend.get_title().set_fontsize(s["legend"])
        for t in ax.texts:                                           # numbers and labels drawn inside the plot
            t.set_fontsize(s["text"])

    fig.suptitle("Metrics plots", fontsize=size["suptitle"])
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig
