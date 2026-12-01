import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
# Ratings: valid range (higher = worse); anything else (e.g. 0 = unknown) -> NaN.
# Continence 7 (urinary catheter) is kept: it is scored 0 in the iNPH scale.
ORDINAL_RANGE = {"gait_ordinal": (1, 8), "balance": (1, 7), "continence": (1, 7)}

# Tests that have a _missing flag (all iNPH-scale tests)
TEST_ROLES = ["walk_s", "walk_steps", "pegboard", "words", "stroop_name", "stroop_interf"]

# Impossible low values -> NaN: (comparison, value). Words have no cutoff: low counts are plausible.
CUTOFFS = {
    "walk_s": ("<=", 5),             # 10 m in 5 s or less
    "walk_steps": ("<=", 10),        # 10 m in 10 steps or fewer
    "pegboard": ("<", 50),
    "stroop_name": ("<", 50),
    "stroop_interf": ("<", 95),
}
_OPS = {"<": lambda x, v: x < v, "<=": lambda x, v: x <= v}

# Plausible walking cadence in the 10 m walk, steps per second (chosen on pre-op data).
# A seconds / steps pair outside this range can't both be right, so both become NaN.
CADENCE = (0.3, 4.0)


# ================================================================ 1. iNPH-scale inputs
def fix_flagged_values(df, flag_col, value_cols, zero_unflagged_to_nan=True, copy=True):
    """Apply a test's _missing flag to its value column(s):
    flag 0 (not performed) and flag 1 (failed) -> NaN; flag 2 (don't know) is left as it is.
    zero_unflagged_to_nan: a value of 0 without any flag is not a real result -> NaN."""
    out = df.copy() if copy else df
    flag = pd.to_numeric(out[flag_col], errors="coerce")
    for col in value_cols:
        value = pd.to_numeric(out[col], errors="coerce")
        if zero_unflagged_to_nan:
            out.loc[(value == 0) & flag.isna(), col] = np.nan
        out.loc[flag.isin([0, 1]), col] = np.nan           # a fail is kept in <column>_fail (see clean_inph_inputs)
    return out


def clean_inph_inputs(df, cols, flag_cols, cutoffs=CUTOFFS, cadence=CADENCE, zero_unflagged_to_nan=True, verbose=True):
    """Clean the iNPH-scale inputs of one time point.

    cols       role -> value column (roles: gait_ordinal, balance, continence + the TEST_ROLES)
    flag_cols  role -> _missing flag column, for every role in TEST_ROLES
    Adds <column>_fail (True where the test was not completed) for every test.
    """
    # --- 0. every role and column must be there
    needed_roles = list(ORDINAL_RANGE) + TEST_ROLES
    missing_roles = [r for r in needed_roles if r not in cols or (r in TEST_ROLES and r not in flag_cols)]
    if missing_roles:
        raise KeyError(f"cols/flag_cols missing roles: {missing_roles}")
    missing_cols = [c for c in [cols[r] for r in needed_roles] + [flag_cols[r] for r in TEST_ROLES] if c not in df.columns]
    if missing_cols:
        raise KeyError(f"columns not found in df: {sorted(set(missing_cols))}")

    out = df.copy()

    # --- 1. ratings: keep the valid range only
    for role, (low, high) in ORDINAL_RANGE.items():
        col = cols[role]
        out.loc[~pd.to_numeric(out[col], errors="coerce").between(low, high), col] = np.nan

    # --- 2. remember failed tests (flag 1) before their values are removed
    for role in TEST_ROLES:
        out[cols[role] + "_fail"] = pd.to_numeric(out[flag_cols[role]], errors="coerce").eq(1)

    # --- 3. impossible low values -> NaN
    for role, (op, limit) in cutoffs.items():
        col = cols[role]
        out.loc[_OPS[op](pd.to_numeric(out[col], errors="coerce"), limit), col] = np.nan

    # --- 4. not performed / failed / unflagged 0 -> NaN
    for role in TEST_ROLES:
        fix_flagged_values(out, flag_cols[role], [cols[role]], zero_unflagged_to_nan, copy=False)

    # --- 5. 10 m walk: seconds and steps must fit together
    seconds = pd.to_numeric(out[cols["walk_s"]], errors="coerce")
    steps = pd.to_numeric(out[cols["walk_steps"]], errors="coerce")
    steps_per_second = steps / seconds
    implausible = (steps_per_second < cadence[0]) | (steps_per_second > cadence[1])   # NaN compares as False
    out.loc[implausible, [cols["walk_s"], cols["walk_steps"]]] = np.nan

    if verbose:
        rows = [(role, cols[role], int(out[cols[role]].isna().sum()),
                 int(out[cols[role] + "_fail"].sum()) if role in TEST_ROLES else "-")
                for role in needed_roles]
        print(pd.DataFrame(rows, columns=["role", "column", "NaN", "fail"]).to_string(index=False))
        print(f"walk pairs outside {cadence[0]}-{cadence[1]} steps/s -> NaN: "
              f"{int(implausible.sum())} of {int(steps_per_second.notna().sum())}")
    return out


def add_walk_model_features(df, s_col, n_col, cap_s=100, cap_n=100):
    """Model copies <column>_model of the CLEANED 10 m walk columns (fails and impossible values are already NaN).
    cap_s / cap_n: very slow walks are capped at this value; None = no cap."""
    out = df.copy()
    out[s_col + "_model"] = pd.to_numeric(out[s_col], errors="coerce").clip(upper=cap_s)
    out[n_col + "_model"] = pd.to_numeric(out[n_col], errors="coerce").clip(upper=cap_n)
    return out


def check_inph_inputs(df, cols, flag_cols, head=12):
    """Read-only overview of the RAW inputs of one time point (run before cleaning):
    rating counts, how flags and values go together, zeros, and the lowest / highest values."""
    for role in ORDINAL_RANGE:
        value = pd.to_numeric(df[cols[role]], errors="coerce")
        print(f"\n== {role}: {cols[role]}")
        print(value.value_counts(dropna=False).sort_index().to_string())
    for role in TEST_ROLES:
        value = pd.to_numeric(df[cols[role]], errors="coerce")
        flag = pd.to_numeric(df[flag_cols[role]], errors="coerce").fillna(-1)       # -1 = no flag
        print(f"\n== {role}: {cols[role]}   (flag: {flag_cols[role]}; -1 = no flag)")
        print(pd.crosstab(flag, value.notna(), rownames=["flag"], colnames=["has value"]).to_string())
        print(pd.crosstab(value.eq(0), flag, rownames=["value is 0"], colnames=["flag"]).to_string())
        known = value.dropna()
        print("non-integer share:", round(float((known % 1 != 0).mean()), 3) if len(known) else None)
        print("lowest :", known.sort_values().head(head).tolist())
        print("highest:", known.sort_values().tail(head).tolist())


# ================================================================ 2. tests with seconds + steps (TUG)
def check_timed_test(df, s_col, n_col, flag_col, head=15):
    """Read-only overview of a test measured in seconds and steps with a _missing flag (run on the raw data)."""
    seconds = pd.to_numeric(df[s_col], errors="coerce")
    steps = pd.to_numeric(df[n_col], errors="coerce")
    flag = pd.to_numeric(df[flag_col], errors="coerce").fillna(-1)                  # -1 = no flag
    for name, value in ((s_col, seconds), (n_col, steps)):
        known = value.dropna()
        print(f"\n== {name}   (flag -1 = no flag)")
        print(pd.crosstab(flag, value.notna(), rownames=["flag"], colnames=["has value"]).to_string())
        print("zeros by flag:", {k: int(x) for k, x in value.eq(0).groupby(flag).sum().items()})
        print("lowest :", known.sort_values().head(head).tolist())
        print("highest:", known.sort_values().tail(head).tolist())
    steps_per_second = (steps / seconds)[(seconds > 0) & (steps > 0)]
    print("\nsteps per second:")
    print(steps_per_second.describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).round(2).to_string())


def clean_timed_test(df, s_col, n_col, flag_col, s_lower, n_lower, rate=(0.3, 4.0), cap_s=None, cap_n=None):
    """Clean a seconds + steps test (e.g. TUG):
        values <= s_lower / n_lower (including 0), not performed and failed  -> NaN
        failed (flag 1)                                                     -> kept in <s_col>_fail
        steps per second outside `rate`                                     -> both NaN
    Adds <column>_model copies, capped at cap_s / cap_n if given (None = no cap)."""
    out = df.copy()
    flag = pd.to_numeric(out[flag_col], errors="coerce")
    out[s_col + "_fail"] = flag.eq(1)

    for col, lower in ((s_col, s_lower), (n_col, n_lower)):
        value = pd.to_numeric(out[col], errors="coerce")
        out[col] = value.where((value > lower) & ~flag.isin([0, 1]))

    steps_per_second = out[n_col] / out[s_col]
    implausible = (steps_per_second < rate[0]) | (steps_per_second > rate[1])           # NaN compares as False
    out.loc[implausible, [s_col, n_col]] = np.nan

    out[s_col + "_model"] = out[s_col] if cap_s is None else out[s_col].clip(upper=cap_s)
    out[n_col + "_model"] = out[n_col] if cap_n is None else out[n_col].clip(upper=cap_n)
    print(f"{s_col}: NaN {int(out[s_col].isna().sum())} | {n_col}: NaN {int(out[n_col].isna().sum())} | "
          f"fail {int(out[s_col + '_fail'].sum())} | pairs outside {rate[0]}-{rate[1]} steps/s: "
          f"{int(implausible.sum())} of {int(steps_per_second.notna().sum())}")
    return out


# ================================================================ 3. single-score tests (MMSE, neuropsychology)
def check_score_test(df, col, flag_col, head=15):
    """Read-only overview of a test with one value and a _missing flag (run before building the feature)."""
    value = pd.to_numeric(df[col], errors="coerce")
    flag = pd.to_numeric(df[flag_col], errors="coerce").fillna(-1)                  # -1 = no flag
    known = value.dropna()
    print(f"\n== {col}   (flag -1 = no flag)")
    print(pd.crosstab(flag, value.notna(), rownames=["flag"], colnames=["has value"]).to_string())
    print("zeros by flag:", {k: int(x) for k, x in value.eq(0).groupby(flag).sum().items()})
    print("non-integer share:", round(float((known % 1 != 0).mean()), 3) if len(known) else None)
    print("lowest :", known.sort_values().head(head).tolist())
    print("highest:", known.sort_values().tail(head).tolist())


def make_test_feature(df, col, flag_col, valid=(None, None), cap=None, missing_values=(), unknown_code=-1,
                      zero_unflagged_to_nan=True):
    """Model feature <col>_model for one test; the original column is not changed.
        outside `valid` (low, high), placeholder codes in `missing_values`, not performed (flag 0),
        failed (flag 1) and unflagged 0                                       -> unknown_code
        above `cap`                                                           -> cap (None = no cap)
        failed (flag 1)                                                       -> kept in <col>_fail
    unknown_code = -1 is temporary: the model table turns it into NaN."""
    out = df.copy()
    value = pd.to_numeric(out[col], errors="coerce")
    flag = pd.to_numeric(out[flag_col], errors="coerce")
    out[col + "_fail"] = flag.eq(1)

    keep = ~flag.isin([0, 1]) & ~value.isin(list(missing_values))
    low, high = valid
    if low is not None:
        keep &= value >= low
    if high is not None:
        keep &= value <= high
    if zero_unflagged_to_nan:
        keep &= ~((value == 0) & flag.isna())
    feature = value.where(keep)

    n_capped = int((feature > cap).sum()) if cap is not None else 0
    if cap is not None:
        feature = feature.clip(upper=cap)
    out[col + "_model"] = feature.fillna(unknown_code)
    print(f"{col}: values {int(feature.notna().sum())} | unknown ({unknown_code}) {int(feature.isna().sum())} "
          f"| fail {int(out[col + '_fail'].sum())} | capped {n_capped}")
    return out


def make_test_features(df, specs, unknown_code=-1):
    """make_test_feature for every test in specs = {col: (flag_col, valid, cap[, missing_values])}."""
    for col, (flag_col, valid, cap, *missing) in specs.items():
        missing_values = tuple(missing[0]) if missing else ()
        df = make_test_feature(df, col, flag_col, valid, cap, missing_values, unknown_code)
    return df
