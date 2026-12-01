import numpy as np
import pandas as pd

# ---------------------------------------------------------------- conversion tables
# Ratings -> domain points (paper Table 2). Higher rating = worse.
_GAIT = {1: 100, 2: 86, 3: 71, 4: 57, 5: 43, 6: 29, 7: 14, 8: 0}
_BALANCE = {1: 100, 2: 83, 3: 67, 4: 50, 5: 33, 6: 17, 7: 0}
_CONT = {1: 100, 2: 80, 3: 60, 4: 40, 5: 20, 6: 0,
         7: 0}                      # 7 = urinary catheter: scored 0


def _above(x):
    """Smallest number above x: the lower edge of a bin the paper writes as '> x'."""
    return np.nextafter(x, np.inf)


_INF = np.inf

# Test results -> points (paper Tables 2 and 3).
# Each entry is (lower edges of the bins, points of each bin): a value gets the points of the last edge it reaches.
# Where the paper leaves a gap between two printed ranges, the bins meet in the middle of the gap.
TABLES = {
    # seconds: faster = more points
    "pegboard":      ([-_INF, 79, 87.5, 96.5, 105.5, 114.5, 128.5, 144.5, 173.5, 245.5, _above(600)],
                      [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]),
    # number of words: more = more points
    "words":         ([-_INF, 11, 14.5, 18.5, 21.5, 25.5, 27.5, 29.5, 31.5, 37.5, _above(44)],
                      [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]),
    # seconds
    "stroop_name":   ([-_INF, 68, 77.5, 81.5, 87.5, 96.5, 106.5, 121.5, 134.5, 171.5, _above(300)],
                      [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]),
    # seconds; the slowest bin (> 600 s) still gives 20 points, a failed test 10 (see FAIL_SCORE)
    "stroop_interf": ([-_INF, 132, 160.5, 188.5, 210.5, 239.5, 298.5, 385.5, _above(600)],
                      [100, 90, 80, 70, 60, 50, 40, 30, 20]),
    # seconds for 10 m
    "walk_s":        ([-_INF, 8.75, 9.375, 9.875, 10.375, 10.875, 11.625, 13.125, 16.125, 19.375, _above(27)],
                      [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]),
    # steps for 10 m
    "walk_steps":    ([-_INF, 15.5, 16.625, 17.375, 18.125, 19.375, 20.375, 21.375, 23.875, 27.375, _above(40)],
                      [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]),
}

# Points for a failed (not completed) test: the paper says "or fail = 0", except Stroop interference "Fail = 10".
FAIL_SCORE = {"walk_s": 0, "walk_steps": 0, "pegboard": 0, "words": 0, "stroop_name": 0, "stroop_interf": 10}

# Tests where 0 or a negative value is impossible (a blank filled with 0 must not score as the fastest result).
# Words are not here: 0 remembered words is a real result.
POSITIVE_ONLY = ("walk_s", "walk_steps", "pegboard", "stroop_name", "stroop_interf")


# ---------------------------------------------------------------- scoring
def calc_inph_scale(df, cols, fail_cols=None, tables=TABLES, min_domains=1):
    """iNPH scale and its four domains for ONE time point.

    df          data after clean_inph_inputs
    cols        role -> column name, roles: gait_ordinal, walk_s, walk_steps, balance, continence,
                pegboard, words, stroop_name, stroop_interf
    fail_cols   role -> fail-indicator column; by default <column>_fail where it exists
    min_domains fewer available domains -> scale is NaN

    Returns a DataFrame with gait_domain, balance_domain, neuropsych_domain, continence_domain, n_domains, inph_scale.
    """
    if fail_cols is None:
        fail_cols = {role: cols[role] + "_fail" for role in FAIL_SCORE
                     if role in cols and cols[role] + "_fail" in df.columns}

    def score_test(role):
        """Points of one timed / counted test; failed tests get their fail score; no result -> NaN."""
        edges, points = tables[role]
        x = pd.to_numeric(df[cols[role]], errors="coerce").to_numpy(dtype=float)
        if role in POSITIVE_ONLY:
            x = np.where(x <= 0, np.nan, x)
        bin_index = np.searchsorted(edges, x, side="right") - 1          # which bin each value falls into
        scores = np.asarray(points, dtype=float)[np.clip(bin_index, 0, None)]
        scores = np.where(np.isnan(x), np.nan, scores)
        if role in fail_cols:                                             # failed test, no value -> fail score
            failed = df[fail_cols[role]].eq(True).to_numpy()
            scores = np.where(failed & np.isnan(x), FAIL_SCORE[role], scores)
        return pd.Series(scores, index=df.index)

    def score_rating(role, mapping):
        """Points of one rating; values outside the mapping (e.g. 0 = unknown) -> NaN."""
        return pd.to_numeric(df[cols[role]], errors="coerce").map(mapping).astype(float)

    # 1. the four domains (a domain is the mean of whichever of its parts are available)
    domains = pd.DataFrame(index=df.index)
    domains["gait_domain"] = pd.concat([score_rating("gait_ordinal", _GAIT),
                                        score_test("walk_steps"),
                                        score_test("walk_s")], axis=1).mean(axis=1)
    domains["balance_domain"] = score_rating("balance", _BALANCE)
    domains["neuropsych_domain"] = pd.concat([score_test(role) for role in
                                              ("pegboard", "words", "stroop_name", "stroop_interf")], axis=1).mean(axis=1)
    domains["continence_domain"] = score_rating("continence", _CONT)

    # 2. the scale: weighted mean of the available domains (gait counts double)
    weights = np.array([2, 1, 1, 1])                                      # gait, balance, neuropsych, continence
    available = domains.notna()
    weighted_sum = (domains.fillna(0) * weights).sum(axis=1)
    weight_total = (available * weights).sum(axis=1)

    domains["n_domains"] = available.sum(axis=1)
    domains["inph_scale"] = (weighted_sum / weight_total).where(domains["n_domains"] >= min_domains)
    return domains
