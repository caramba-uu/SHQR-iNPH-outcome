import json
import os

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- variable names
LABELS = {
    "Age at operation": "Age at operation, years",
    "sex_male": "Male sex",
    "operation_year": "Year of operation",
    "asa_3_4": "ASA class 3-4",
    "asa_class": "ASA class, 1-4",
    "PREOP_Intermittent_claudication": "Intermittent claudication",
    "PREOP_Diabetes": "Diabetes",
    "PREOP_Hypertension": "Hypertension",
    "PREOP_Heart_disease": "Heart disease",
    "PREOP_Stroke": "Stroke",
    "PREOP_Gait_disturbance_Debut": "Gait disturbance at onset",
    "PREOP_Balance_disorder_Debut": "Balance disorder at onset",
    "PREOP_Incontinence_at_onset_patient_perception": "Incontinence at onset",
    "PREOP_Cognitive_disorder_Debut": "Cognitive disorder at onset",
    "symptom_duration_years": "Symptom duration, years",
    "days_exam_to_op": "Pre-op examination to operation, days",
    "days_decision_to_op": "Decision to operation, days",
    "days_referral_to_op": "Referral to operation, days",
    "PREOP_Infusion test": "Infusion test performed",
    "PREOP_Pinpoint_test": "Tap test performed",
    "PREOP_Tongue_test_longterm": "Long-term lumbar drainage performed",
    "PREOP_Taptest_volume_ml": "Tap-test volume, ml",
    "PREOP_Evans_index": "Evans index",
    "PREOP_Temporalhorn": "Temporal horn",
    "PREOP_Callosumvinkeln": "Callosal angle, degrees",
    "PREOP_Changes_in_white_substance_WMC": "White matter changes, grade 0-3",
    "PREOP_Fissura_sylvii": "Disproportionately wide Sylvian fissure",
    "PREOP_Infarcts": "Infarcts",
    "PREOP_Compressed_convexity_furrows/sulci": "Compressed convexity sulci",
    "preop_inph_scale": "iNPH scale, 0-100",
    "PREOP_Gait_disruption_scale": "Gait scale, 1 (normal) - 8",
    "PREOP_Balance_scale": "Balance scale, 1 (best) - 7",
    "PREOP_Incontinence_before_operation": "Continence scale, 1 (normal) - 6",
    "PREOP_catheter": "Urinary catheter",
    "PREOP_10_m_walking_s_model": "10 m walk, s",
    "PREOP_10m_gait_number_of_steps_model": "10 m walk, steps",
    "PREOP_10_m_walking_s_fail": "10 m walk not completed",
    "PREOP_TUG_in_number_of_seconds_model": "Timed Up and Go, s",
    "PREOP_TUG in number of steps_model": "Timed Up and Go, steps",
    "PREOP_TUG_in_number_of_seconds_fail": "Timed Up and Go not completed",
    "PREOP_Mini-mental test_model": "MMSE, 0-30",
    "PREOP_Mini-mental test_fail": "MMSE not completed",
    "PREOP_Grooved_pegboard_s_model": "Grooved pegboard, s",
    "PREOP_Grooved_pegboard_s_fail": "Grooved pegboard not completed",
    "PREOP_Remembered_words_count_model": "Remembered words, count",
    "PREOP_Remembered_words_count_fail": "Remembered words not completed",
    "PREOP_Stroop_test_name_color_s_model": "Stroop colour naming, s",
    "PREOP_Stroop_test_name_color_s_fail": "Stroop colour naming not completed",
    "PREOP_Stroop_test_interference_s_model": "Stroop interference, s",
    "PREOP_Stroop_test_interference_s_fail": "Stroop interference not completed",
    "PREOP_Ranking_scale": "Modified Rankin Scale, 0-5",
    "PREOP_Consciousness impairment": "Consciousness impairment, scale 1-8",
    "PREOP_EQ5D_Rörlighet": "EQ-5D mobility, 1-5",
    "PREOP_EQ5D_Personal_care": "EQ-5D self-care, 1-5",
    "PREOP_EQ5D_Common_activities": "EQ-5D usual activities, 1-5",
    "PREOP_EQ5D_Pain/Discomfort": "EQ-5D pain/discomfort, 1-5",
    "PREOP_EQ5D_Anxiety/Depression": "EQ-5D anxiety/depression, 1-5",
    "eq5d_vas": "EQ VAS, 0-100",
    "Elective operation": "Elective operation",
    "valve_adjustable": "Adjustable valve",
    "antisiphon": "Antisiphon device",
    "distal_peritoneal": "Distal catheter in the peritoneum",
    # outcome / follow-up
    "postop3m_inph_scale": "iNPH scale at 3 months, 0-100",
    "label_change": "Change behind the label (3 months - pre-op), points",
    "label": "Improved (label)",
    "postop3m_followup_days": "Operation to 3-month assessment, days",
    "postop3m_complication_before": "Complication before the 3-month assessment",
    "postop3m_change": "Change in iNPH scale (all values), points",
    "postop3m_matched_change": "Change in iNPH scale (component-matched), points",
    "postop3m_gait_change": "Change in gait domain (component-matched), points",
    "postop3m_ratings_change": "Change in iNPH scale (three ratings), points",
    "postop3m_n_shared_components": "Components shared pre-op and at 3 months, 1-9",
    "postop3m_n_shared_gait": "Gait components shared pre-op and at 3 months, 0-3",
    "postop3m_n_shared_domains": "Domains shared pre-op and at 3 months, 1-4",
    "preop_n_domains": "Domains in the pre-op iNPH scale, 1-4",
    "postop3m_n_domains": "Domains in the 3-month iNPH scale, 1-4",
}
SECTION_NAMES = {
    "demographics": "Demographics", "era": "Demographics", "general_health": "General health and comorbidity",
    "symptom_history": "Symptom history", "timing": "Care pathway", "csf_workup": "CSF work-up",
    "radiology": "Radiology", "inph_scale": "iNPH scale and clinical ratings", "ratings": "iNPH scale and clinical ratings",
    "walk_test": "Gait tests", "tug": "Gait tests", "cognition_mmse": "Cognition", "neuropsychology": "Cognition",
    "disability": "Disability", "eq5d": "Quality of life (EQ-5D)", "surgery": "Surgery", "centre": "Centre",
}
SECTION_ORDER = ["Demographics", "General health and comorbidity", "Symptom history", "iNPH scale and clinical ratings",
                 "Gait tests", "Cognition", "Disability", "Quality of life (EQ-5D)", "Radiology", "CSF work-up",
                 "Care pathway", "Surgery", "Centre", "Outcome and follow-up", "Other"]

# one-hot sets -> one categorical variable: (label, section, {column: level}, level when every column is 0)
CATEGORICAL_SETS = {
    "centre": ("Registering centre", "Centre", "center_", None),
    "catheter": ("Catheter type", "Surgery", "catheter_", None),
    "drainage": ("Long-term drainage type", "CSF work-up", "drainage_", "none performed"),
}
OUTCOME_COLS = ["postop3m_inph_scale", "label_change", "label", "postop3m_followup_days", "postop3m_complication_before",
                "postop3m_change", "postop3m_ratings_change", "postop3m_matched_change", "postop3m_gait_change",
                "postop3m_n_shared_components",
                "postop3m_n_shared_domains", "postop3m_n_shared_gait", "preop_n_domains", "postop3m_n_domains"]
ORDINAL_OUTCOME = {"postop3m_n_shared_components", "postop3m_n_shared_domains", "postop3m_n_shared_gait",
                   "preop_n_domains", "postop3m_n_domains"}
SKIP = {"pat_id_export", "label_timepoint", "clear", "split"}


# ---------------------------------------------------------------- 1. data: cohort, variables, one-hot -> categorical
def load_cohort(split_files, cleaned_csv, meta_json):
    """Patients, label and split from the split files; all cleaned values from cleaned_data.csv."""
    parts = []
    for name, path in split_files.items():
        d = pd.read_csv(path, usecols=lambda c: c in ("pat_id_export", "label", "label_change"))
        d["split"] = name
        parts.append(d)
    cohort = pd.concat(parts, ignore_index=True)
    if cohort["pat_id_export"].duplicated().any():
        raise ValueError("a patient is in more than one split file")
    cleaned = pd.read_csv(cleaned_csv)
    with open(meta_json, encoding="utf-8") as f:
        meta = json.load(f)
    df = cohort.merge(cleaned.drop(columns=["label", "label_change"], errors="ignore"), on="pat_id_export",
                      how="left", validate="one_to_one")
    missing_ids = df["preop_inph_scale"].isna().sum() if "preop_inph_scale" in df else 0
    print(f"{len(df)} patients ({', '.join(f'{k} {v}' for k, v in df['split'].value_counts().items())})"
          + (f" | {missing_ids} not found in cleaned_data.csv" if missing_ids else ""))
    return df, meta


def variable_plan(df, meta):
    """(column or set name, kind, section, label) for every reportable variable, in table order."""
    types = {c: k for k, cols in meta["column_types"].items() for c in cols}
    section_of = {c: SECTION_NAMES.get(g, "Other") for g, cols in meta.get("feature_groups_detailed", {}).items() for c in cols}
    plan, used = [], set()
    for key, (label, section, prefix, _) in CATEGORICAL_SETS.items():
        cols = [c for c in df.columns if c.startswith(prefix)]
        if cols:
            plan.append((key, "categorical_set", section, label))
            used |= set(cols)
    if {"imaging_ct", "imaging_mri"} <= set(df.columns):
        plan.append(("imaging", "categorical_set", "Radiology", "Imaging modality"))
        used |= {"imaging_ct", "imaging_mri"}
    for c in df.columns:
        if c in used or c in SKIP or c in OUTCOME_COLS:
            continue
        kind = types.get(c)
        if kind in ("binary", "ordinal", "continuous") or (kind == "id" and c == "operation_year"):
            kind = "continuous" if c == "operation_year" else kind
            plan.append((c, kind, section_of.get(c, "Other"), LABELS.get(c, c)))
    for c in OUTCOME_COLS:
        if c in df.columns and df[c].notna().any():
            kind = "binary" if c in ("label", "postop3m_complication_before") else (
                "ordinal" if c in ORDINAL_OUTCOME else "continuous")
            plan.append((c, kind, "Outcome and follow-up", LABELS.get(c, c)))
    order = {s: i for i, s in enumerate(SECTION_ORDER)}
    return sorted(plan, key=lambda p: order.get(p[2], len(order)))     # stable: keeps the order within a section


def categorical_series(df, key):
    """One categorical variable from a one-hot set (NaN where unknown)."""
    if key == "imaging":
        ct, mri = df["imaging_ct"], df["imaging_mri"]
        out = pd.Series(np.select([(ct == 1) & (mri == 1), ct == 1, mri == 1], ["CT and MRI", "CT", "MRI"], default=None),
                        index=df.index, dtype="object")
        return out.where(ct.notna() & mri.notna())
    _, _, prefix, none_level = CATEGORICAL_SETS[key]
    cols = [c for c in df.columns if c.startswith(prefix)]
    block = df[cols]
    out = pd.Series(None, index=df.index, dtype="object")
    known = block.notna().all(axis=1)
    has = known & (block.fillna(0).sum(axis=1) > 0)
    out[has] = block[has].idxmax(axis=1).str.replace(prefix, "", regex=False).str.replace("_", " ")
    if none_level is not None:
        out[known & ~has] = none_level
    return out


# ---------------------------------------------------------------- 2. statistics and formatting
def _decimals(x):
    x = x.dropna()
    if len(x) == 0 or (x % 1 == 0).all():
        return 0
    return 2 if x.abs().max() <= 1 else 1


def fmt_continuous(x, d, mean_sd):
    x = x.dropna()
    if len(x) == 0:
        return ""
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    s = f"{med:.{d}f} [{q1:.{d}f}, {q3:.{d}f}]"                       # comma: ranges can be negative
    return s + (f"; {x.mean():.{d}f} ({x.std():.{d}f})" if mean_sd else "")


def fmt_count(n, total):
    return f"{n} ({100 * n / total:.1f})" if total else ""


def smd_continuous(a, b):
    a, b = a.dropna(), b.dropna()
    sd = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / sd if sd > 0 else np.nan


def smd_binary(a, b):
    p1, p2 = a.dropna().mean(), b.dropna().mean()
    sd = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return (p1 - p2) / sd if sd > 0 else np.nan


def p_continuous(groups):
    groups = [g.dropna() for g in groups if g.notna().any()]
    if len(groups) < 2:
        return np.nan
    try:
        if len(groups) == 2:
            return stats.mannwhitneyu(*groups, alternative="two-sided").pvalue
        return stats.kruskal(*groups).pvalue
    except ValueError:                                        # all values identical
        return np.nan


def p_categorical(values, group):
    table = pd.crosstab(values, group)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    if table.shape == (2, 2) and (stats.contingency.expected_freq(table.values) < 5).any():
        return stats.fisher_exact(table.values)[1]
    return stats.chi2_contingency(table.values)[1]


def fmt_p(p):
    if pd.isna(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- 3. the table
def baseline_table(df, meta, by=None, group_labels=None, mean_sd=False, ordinal_levels=True, exclude=(), smd=True,
                   p_values=True, include=None, outcomes=True):
    """Table 1: one row per variable, plus one row per level for categorical and ordinal variables.

    by            column to compare groups on (e.g. "label" or "split"); None = overall only
    group_labels  {value: column title}; also sets the column order, e.g. {0: "No improvement", 1: "Improvement"}
    exclude       variables to leave out (column names or table labels)
    include       only these columns (None = all); a one-hot set (centre, catheter, drainage, imaging) is shown if any of
                  its columns is included
    outcomes      False: leave out the "Outcome and follow-up" section
    smd           standardized mean difference column (only when `by` has exactly two groups)
    p_values      p-value column (only when `by` is given)
    """
    # --- 1. the columns of the table: Overall, then one per group
    groups = []                                                       # [(column title, True/False per patient)]
    if by is not None:
        names = group_labels or {}
        values = [g for g in names if (df[by] == g).any()] or sorted(df[by].dropna().unique())
        groups = [(str(names.get(g, g)), df[by] == g) for g in values]
    columns = [("Overall", pd.Series(True, index=df.index))] + groups
    two_groups = len(groups) == 2
    rows = []

    def add_row(section, variable, level, cells, n, missing, smd_value=np.nan, p=np.nan):
        """Append one row. cells = {column title: formatted statistic}."""
        is_variable_row = bool(variable) and level == ""
        row = {"section": section, "variable": variable, "level": level, "n": n, "missing_n": missing,
               "missing_%": round(100 * missing / len(df), 1) if is_variable_row else ""}
        row.update(cells)
        if by is not None and smd and two_groups:
            row["SMD"] = "" if pd.isna(smd_value) else f"{smd_value:.2f}"
        if by is not None and p_values:
            row["p"] = fmt_p(p)
        rows.append(row)

    def smd_between_groups(x, smd_function):
        return smd_function(x[groups[0][1]], x[groups[1][1]]) if two_groups else np.nan

    def summary_row(section, label, x):
        """Continuous or ordinal variable: median [IQR] per column, SMD, rank test."""
        known = x.notna()
        decimals = _decimals(x)
        cells = {name: fmt_continuous(x[mask], decimals, mean_sd) for name, mask in columns}
        p = p_continuous([x[mask] for _, mask in groups]) if groups else np.nan
        add_row(section, label, "", cells, int(known.sum()), int((~known).sum()),
                smd_between_groups(x, smd_continuous), p)

    def level_rows(section, label, x, levels):
        """One row per level: n (%) of the patients with a known value."""
        known = x.notna()
        for level in levels:
            is_level = (x == level).astype(float).where(known)
            cells = {name: fmt_count(int((is_level[mask] == 1).sum()), int(known[mask].sum())) for name, mask in columns}
            is_whole = isinstance(level, (int, float, np.floating)) and float(level).is_integer()
            add_row(section, label, str(int(level)) if is_whole else str(level), cells, int((is_level == 1).sum()), "",
                    smd_between_groups(is_level, smd_binary))

    # --- 2. first row: number of patients per column
    add_row("", "Patients", "", {name: f"n = {int(mask.sum())}" for name, mask in columns}, len(df), 0)
    rows[-1]["missing_%"] = ""

    # --- 3. one block per variable
    set_columns = {key: [c for c in df.columns if c.startswith(prefix)] for key, (_, _, prefix, _) in CATEGORICAL_SETS.items()}
    set_columns["imaging"] = ["imaging_ct", "imaging_mri"]
    for key, kind, section, label in variable_plan(df, meta):
        if key in exclude or label in exclude:
            continue
        if section == "Outcome and follow-up" and not outcomes:
            continue
        if include is not None and section != "Outcome and follow-up":
            members = set_columns.get(key, [key]) if kind == "categorical_set" else [key]
            if not set(members) & set(include):
                continue

        if kind == "continuous":
            summary_row(section, label, pd.to_numeric(df[key], errors="coerce"))

        elif kind == "ordinal":                                       # median [IQR], then n (%) per level
            x = df[key]
            summary_row(section, label, x)
            if ordinal_levels:
                level_rows(section, label, x, sorted(x.dropna().unique()))

        elif kind == "binary":                                        # n (%) with value 1
            x = df[key]
            known = x.notna()
            cells = {name: fmt_count(int((x[mask] == 1).sum()), int(known[mask].sum())) for name, mask in columns}
            p = p_categorical(x[known], df.loc[known, by]) if groups else np.nan
            add_row(section, label, "", cells, int(known.sum()), int((~known).sum()), smd_between_groups(x, smd_binary), p)

        else:                                                         # categorical_set: header row, then one row per level
            x = categorical_series(df, key)
            known = x.notna()
            p = p_categorical(x[known], df.loc[known, by]) if groups else np.nan
            add_row(section, label, "", {name: "" for name, _ in columns}, int(known.sum()), int((~known).sum()), np.nan, p)
            level_rows(section, label, x, x.dropna().value_counts().index.tolist())

    table = pd.DataFrame(rows)
    table["missing_n"] = table["missing_n"].astype(object)
    return table


def kind_legend(mean_sd):
    cont = "median [IQR]" + ("; mean (SD)" if mean_sd else "")
    return (f"Continuous and ordinal variables: {cont}. Categorical variables, binary variables and ordinal levels: "
            "n (%), percentages of patients with a known value. missing_n / missing_%: patients without a value. "
            "SMD: standardized mean difference (first minus second group; |SMD| > 0.1 = notable imbalance). "
            "p: Mann-Whitney U or Kruskal-Wallis (continuous, ordinal), chi-square or Fisher's exact (categorical).")


def save(table, out_dir, name="baseline_characteristics", legend=""):
    """CSV, HTML (with the legend) and, if openpyxl is installed, Excel."""
    os.makedirs(out_dir, exist_ok=True)
    table.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    html = table.to_html(index=False, border=0, na_rep="")
    with open(os.path.join(out_dir, f"{name}.html"), "w", encoding="utf-8") as f:
        f.write(f"<!doctype html><meta charset='utf-8'><style>body{{font-family:system-ui,sans-serif;font-size:12px}}"
                f"td,th{{padding:2px 8px;border-bottom:1px solid #ddd;text-align:left}}</style><p>{legend}</p>{html}")
    try:
        table.to_excel(os.path.join(out_dir, f"{name}.xlsx"), index=False)
        saved = "csv, html, xlsx"
    except ImportError:
        saved = "csv, html (install openpyxl for Excel)"
    print(f"saved {name} ({saved}) to {out_dir}")
