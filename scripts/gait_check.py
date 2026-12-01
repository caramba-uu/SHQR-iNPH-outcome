import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GAIT_COLS = dict(                                         # pre-op columns (cleaned, not capped) in spss_df
    walk_s="PREOP_10_m_walking_s",
    walk_steps="PREOP_10m_gait_number_of_steps",
    tug_s="PREOP_TUG_in_number_of_seconds",
    tug_steps="PREOP_TUG in number of steps",
    gait="PREOP_Gait_disruption_scale",
    balance="PREOP_Balance_scale",
)
RATING_RANGE = {"gait": (1, 8), "balance": (1, 7)}
CONTINUOUS = ["walk_s", "walk_steps", "tug_s", "tug_steps"]
# pairs whose ratio should be stable between patients (e.g. walk seconds / TUG seconds)
PAIRS = [("walk_s", "tug_s"), ("walk_steps", "tug_steps"), ("walk_s", "walk_steps"), ("tug_s", "tug_steps")]


def robust_z(x):
    """Modified z-score: (x - median) / (1.4826 * MAD). |z| > 3.5 is the usual outlier cut (Iglewicz & Hoaglin)."""
    x = pd.Series(x, dtype=float)
    median = x.median()
    mad = (x - median).abs().median()
    return (x - median) / (1.4826 * mad) if mad > 0 else x * np.nan


def gait_values(df, cols=GAIT_COLS):
    """Numeric copy with short names; ratings outside their scale (0 = unknown) and times / steps <= 0 -> NaN."""
    d = pd.DataFrame({short: pd.to_numeric(df[col], errors="coerce") for short, col in cols.items()}, index=df.index)
    for rating, (low, high) in RATING_RANGE.items():
        d[rating] = d[rating].where(d[rating].between(low, high))
    for measure in CONTINUOUS:
        d[measure] = d[measure].where(d[measure] > 0)
    return d


def _group_z(x, groups, min_group):
    """Robust z within each group (e.g. patients with the same gait rating); groups below min_group -> NaN."""
    return x.groupby(groups).transform(lambda v: robust_z(v) if v.notna().sum() >= min_group else v * np.nan)


def check_gait_consistency(df, cols=GAIT_COLS, z_cut=3.5, min_group=10, ratio_by="gait"):
    """Print correlations between the measures and return (values, flags): one True/False column per check.

    Checks (all on log scale, because times and step counts are right-skewed):
      a/b          the ratio of two measures is far from the usual ratio
                   (ratio_by="gait": compared with patients of the same gait rating, since ratios vary more in
                    severely impaired patients; None: compared with all patients)
      measure | r  the measure is far from patients with the same rating r
      gait vs balance  the two ratings disagree much more than usual
    """
    d = gait_values(df, cols)
    log_d = d[CONTINUOUS].apply(np.log)

    # --- overview: all measures point the same way, so every correlation should be positive
    present = d.notna().astype(int)
    print("Spearman correlation (all measures: higher = worse, so all should be positive):")
    print(d.corr(method="spearman").round(2).to_string())
    print("\npatients with both values:")
    print((present.T @ present).to_string())

    flags = pd.DataFrame(index=d.index)

    # --- 1. ratios between two measures
    for a, b in PAIRS:
        ratio = log_d[a] - log_d[b]
        z = _group_z(ratio, d[ratio_by], min_group) if ratio_by else robust_z(ratio)
        flags[f"{a}/{b}"] = z.abs() > z_cut

    # --- 2. each measure against patients with the same rating
    for rating in RATING_RANGE:
        for measure in CONTINUOUS:
            flags[f"{measure} | {rating}"] = _group_z(log_d[measure], d[rating], min_group).abs() > z_cut

    # --- 3. the two ratings against each other (both rescaled to 0-1)
    gait_01 = (d["gait"] - 1) / 7
    balance_01 = (d["balance"] - 1) / 6
    flags["gait vs balance"] = robust_z(gait_01 - balance_01).abs() > z_cut

    flags["n_flags"] = flags.sum(axis=1)
    print("\nflags per check:")
    print(flags.drop(columns="n_flags").sum().to_string())
    print("\npatients by number of flags:", flags["n_flags"].value_counts().sort_index().to_dict())
    return d, flags


def plot_gait_consistency(d, flags, min_flags=2, path=None):
    """Scatter plots (top) and box plots by rating (bottom); patients with >= min_flags flags in red."""
    bad = flags["n_flags"] >= min_flags
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    # top row: pairs of measures
    for ax, (a, b) in zip(axes[0], PAIRS[:3]):
        ax.scatter(d.loc[~bad, a], d.loc[~bad, b], s=8, alpha=0.3, label="ok")
        ax.scatter(d.loc[bad, a], d.loc[bad, b], s=18, color="red", label=f">= {min_flags} flags")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(a)
        ax.set_ylabel(b)
    axes[0, 0].legend()

    # bottom row: one measure per rating level, individual patients jittered on top of the boxes
    for ax, (measure, rating) in zip(axes[1], [("walk_s", "gait"), ("tug_s", "gait"), ("walk_s", "balance")]):
        levels = sorted(d[rating].dropna().unique())
        ax.boxplot([d.loc[d[rating] == level, measure].dropna() for level in levels], showfliers=False)
        ax.set_xticks(range(1, len(levels) + 1))
        ax.set_xticklabels([int(level) for level in levels])
        for i, level in enumerate(levels, start=1):
            sel = (d[rating] == level) & d[measure].notna()
            jitter = np.random.uniform(-0.15, 0.15, sel.sum())
            ax.scatter(np.full(sel.sum(), i) + jitter, d.loc[sel, measure],
                       s=6, alpha=0.25, color=np.where(bad[sel], "red", "tab:blue"))
        ax.set_yscale("log")
        ax.set_xlabel(f"{rating} rating (1 = best)")
        ax.set_ylabel(measure)

    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def suspect_values(flags, min_hits=3):
    """Which single value is probably wrong. Each continuous measure has 4 checks of its own
    (2 ratio checks + within gait rating + within balance rating); it is suspect when >= min_hits of them fired."""
    suspects = pd.DataFrame(index=flags.index)
    for measure in CONTINUOUS:
        own_checks = [c for c in flags.columns
                      if c != "n_flags" and (measure in c.split("/") or c.startswith(f"{measure} |"))]
        suspects[measure] = flags[own_checks].sum(axis=1) >= min_hits
    print(f"suspect values (>= {min_hits} of 4 checks):", suspects.sum().to_dict(),
          "| patients:", int(suspects.any(axis=1).sum()))
    return suspects
