import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=3000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default="data/raw_SHQR_export.xlsx")
args = parser.parse_args()

rng = np.random.default_rng(args.seed)
n = args.n


def blank(values, share):
    # set a share of the values to missing
    values = pd.Series(values, dtype="float")
    values[rng.random(n) < share] = np.nan
    return values


def yes_no(p_yes, share_unknown=0.03):
    # registry coding 1 = No, 2 = Yes, blank = unknown
    return blank(np.where(rng.random(n) < p_yes, 2, 1), share_unknown)


def random_dates(start, end, size=n):
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    return pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, size), unit="D")


df = pd.DataFrame()
df["pat-id-export"] = np.arange(100000, 100000 + n)

# ---------------------------------------------------------------- operation
centres = [11001, 12001, 21001, 41001, 51001, 55010, 63010, 64001]
df["Center"] = blank(rng.choice(centres, n, p=[.22, .18, .1, .15, .15, .08, .06, .06]), 0.005)
year_start = rng.choice(np.arange(2004, 2025), n, p=np.r_[np.full(16, 0.03), np.full(5, 0.104)])   # more patients from 2020
op_date = pd.to_datetime(year_start.astype(str) + "-01-01") + pd.to_timedelta(rng.integers(0, 360, n), unit="D")
df["Operation date"] = op_date
df["Operation type"] = rng.choice([1, 2, 3], n, p=[0.97, 0.02, 0.01])
df["Sex"] = rng.choice(["Male", "Woman"], n, p=[0.62, 0.38])
age = np.clip(rng.normal(75, 6, n), 45, 95).round()
df["Age at operation"] = age
df["Anesthesia classification"] = blank(rng.choice([1, 2, 3, 4], n, p=[.05, .4, .5, .05]), 0.05)
df["Elective operation"] = yes_no(0.9)
df["Adjustable valve"] = yes_no(0.9)
df["Antisiphon as extra accessory"] = blank(rng.choice([1, 2, 3, 9], n, p=[.2, .6, .1, .1]), 0.05)
df["Catheter position distal"] = blank(rng.choice([1, 2, 3], n, p=[.9, .05, .05]), 0.05)
df["Catheter_type"] = blank(rng.choice([1, 2, 3, 4, 5], n, p=[.3, .3, .2, .1, .1]), 0.05)
onset = (op_date.year - rng.integers(0, 8, n)).astype(float)
onset = pd.Series(onset)
onset[rng.random(n) < 0.03] = np.nan
df["Years_since_symptom_onset"] = onset

# ---------------------------------------------------------------- dates before the operation
df["Date_when_referral_arrived"] = op_date - pd.to_timedelta(rng.integers(60, 700, n), unit="D")
df["PREOP_Date_for_neurological_examination"] = op_date - pd.to_timedelta(rng.integers(20, 400, n), unit="D")
df["PREOP_Decision_date_for_operation"] = op_date - pd.to_timedelta(rng.integers(-5, 400, n), unit="D")
df["PREOP_Date_for_radiological_examination"] = op_date - pd.to_timedelta(rng.integers(-10, 500, n), unit="D")
df["PREOP_EQ5D_Letter_sent_date"] = op_date - pd.to_timedelta(rng.integers(-8, 300, n), unit="D")
df["PREOP_EQ5D_Date_letter_received"] = df["PREOP_EQ5D_Letter_sent_date"] + pd.to_timedelta(rng.integers(0, 30, n), unit="D")

# ---------------------------------------------------------------- history and comorbidity (1 = No, 2 = Yes, 0 = don't know)
df["PREOP_Hypertension"] = yes_no(0.6)
df["PREOP_Diabetes"] = yes_no(0.25)
df["PREOP_Heart_disease"] = yes_no(0.28)
df["PREOP_Stroke"] = yes_no(0.16)
df["PREOP_Intermittent_claudication"] = yes_no(0.05)
df["PREOP_Gait_disturbance_Debut"] = yes_no(0.95)
df["PREOP_Balance_disorder_Debut"] = yes_no(0.95)
df["PREOP_Incontinence_at_onset_patient_perception"] = yes_no(0.67)
df["PREOP_Cognitive_disorder_Debut"] = yes_no(0.73)
df["PREOP_Infusion test"] = yes_no(0.47)
df["PREOP_Pinpoint_test"] = yes_no(0.8)
df["PREOP_Tongue_test_longterm"] = yes_no(0.04)
df["PREOP_Taptest_long_term_type"] = blank(rng.choice([1, 2], n), 0.1)
df["PREOP_Taptest_volume_ml"] = blank(np.clip(rng.normal(40, 12, n), 5, 120).round(), 0.45)
df["PREOP_Consciousness impairment"] = blank(rng.choice([1, 2, 3], n, p=[.8, .15, .05]), 0.1)
df["PREOP_Ranking_scale"] = blank(rng.choice([0, 1, 2, 3, 4, 5], n, p=[.02, .1, .3, .4, .15, .03]), 0.03)

# ---------------------------------------------------------------- latent severity and outcome, used for the iNPH-scale inputs
severity = rng.normal(0, 1, n)                                   # higher = worse before surgery
response = 0.6 * severity + 0.025 * (75 - age) + rng.normal(0, 1, n)   # higher = more improvement


def make_test(name, flag_name, level, spread, missing_share, post=False, low=0, direction=1):
    """A test value and its _missing flag (0 not performed, 1 failed, 2 don't know, blank = no flag)."""
    base = level + direction * spread * severity
    if post:
        base = base - direction * spread * 0.5 * response
    value = pd.Series(np.clip(base + rng.normal(0, spread * 0.6, n), low, None).round())
    gone = rng.random(n) < missing_share
    failed = gone & (rng.random(n) < 0.05)
    value[gone] = np.nan
    flag = pd.Series(np.nan, index=range(n))
    flag[gone & ~failed] = 0
    flag[failed] = 1
    flag[~gone & (rng.random(n) < 0.01)] = 2
    return value, flag


def rating(level, high, post=False):
    base = level + severity
    if post:
        base = base - 0.8 * response
    return pd.Series(np.clip(np.round(base + rng.normal(0, 0.7, n)), 1, high))


# pre-op (names in the registry export) and 3 months
PRE = {
    "gait": "PREOP_Gait_disruption_scale", "balance": "PREOP_Balance_scale", "continence": "PREOP_Incontinence_before_operation",
    "walk_s": ("PREOP_10_m_walking_s", "PREOP_10m_walk_missing"),
    "walk_n": ("PREOP_10m_gait_number_of_steps", "PREOP_10m_walk_missing"),
    "peg": ("PREOP_Grooved_pegboard_s", "PREOP_Grooved_pegboard_s_missing"),
    "words": ("PREOP_Remembered_words_count", "PREOP_Remembered_words_count_missing"),
    "stroop_n": ("PREOP_Stroop_test_name_color_s", "PREOP_Stroop_test_name_color_s_missing"),
    "stroop_i": ("PREOP_Stroop_test_interference_s", "PREOP_Stroop_test_interference_s_missing"),
}
POST = {
    "gait": "3MÅN_Gait_disturbance_scale", "balance": "3MONTH_Balance_scale", "continence": "3MONTH_Incontinence",
    "walk_s": ("3 months_10_m_walk_[s]", "3MÅN 10m walk missing"),
    "walk_n": ("3MÅN_10_m_walk_[number_of_steps]", "3MÅN 10m walk missing"),
    "peg": ("3MONTH_Grooved_pegboard_[s]", "3MÅN_Grooved_pegboard_[s]_missing"),
    "words": ("3MONTH_Remembered_words_[count]", "3MÅN_Remembered_words_[count]_missing"),
    "stroop_n": ("3MÅN_Stroop-test,_naming_color_[s]", "3MONTH_Stroop-test,_name_color_[s]_missing"),
    "stroop_i": ("3MONTH_Stroop-test,_interference_[s]", "3MONTH_Stroop-test,_interference_[s]_missing"),
}
# (level, spread, share without result, lowest value, direction); words: higher = better
SPEC = {"walk_s": (15, 5, 0.46, 6, 1), "walk_n": (24, 5, 0.46, 11, 1), "peg": (123, 30, 0.52, 50, 1),
        "words": (25, 6, 0.5, 0, -1), "stroop_n": (94, 20, 0.53, 50, 1), "stroop_i": (215, 50, 0.57, 95, 1)}

for names, post in ((PRE, False), (POST, True)):
    for role in ("gait", "balance", "continence"):
        high = {"gait": 8, "balance": 7, "continence": 7}[role]
        level = {"gait": 4, "balance": 3, "continence": 3}[role]
        values = rating(level, high, post)
        values[rng.random(n) < 0.03] = np.nan
        df[names[role]] = values
    for role, (level, spread, miss, low, direction) in SPEC.items():
        if role == "walk_n":                                     # steps are made below, with the walk time's flag
            continue
        col, flag_col = names[role]
        value, flag = make_test(col, flag_col, level, spread, miss, post, low, direction)
        df[col], df[flag_col] = value, flag
    # walk steps use the walk flag
    col_n = names["walk_n"][0]
    walk_gone = df[names["walk_s"][1]].notna() & df[names["walk_s"][1]].isin([0, 1])
    base = 24 + 5 * severity - (2.5 * response if post else 0)
    steps = pd.Series(np.clip(np.round(base + rng.normal(0, 3, n)), 11, None))
    steps[walk_gone] = np.nan
    df[col_n] = steps
    df[names["walk_s"][0]] = df[names["walk_s"][0]].where(~walk_gone)

# TUG and MMSE (pre-op only)
tug, tug_flag = make_test("tug", "PREOP_TUG_missing", 20, 7, 0.4, False, 5)
df["PREOP_TUG_in_number_of_seconds"], df["PREOP_TUG_missing"] = tug, tug_flag
steps = pd.Series(np.clip(np.round(24 + 6 * severity + rng.normal(0, 4, n)), 7, None))
steps[tug_flag.isin([0, 1])] = np.nan
df["PREOP_TUG in number of steps"] = steps
# TUG at 3 months (only used in the gait consistency check)
tug3 = pd.Series(np.clip(np.round(18 + 6 * severity - 3 * response + rng.normal(0, 4, n)), 5, None))
tug3[rng.random(n) < 0.45] = np.nan
df["3MONTH_TUG_in_number_of_seconds"] = tug3
df["3MONTH_TUG_in_number_of_steps"] = np.clip(np.round(22 + 5 * severity + rng.normal(0, 4, n)), 7, None).astype(float)
df.loc[tug3.isna(), "3MONTH_TUG_in_number_of_steps"] = np.nan
mmse, mmse_flag = make_test("mmse", "PREOP_Mini-mental test missing", 25, 3, 0.08, False, 0, direction=-1)
df["PREOP_Mini-mental test"] = mmse.clip(upper=30)
df["PREOP_Mini-mental test missing"] = mmse_flag
df.loc[df["PREOP_Mini-mental test"] == 0, "PREOP_Mini-mental test"] = np.nan

# 3-month follow-up and events
follow_up = op_date + pd.to_timedelta(np.clip(rng.normal(100, 50, n), 5, 400).round(), unit="D")
follow_up = pd.Series(follow_up)
follow_up[rng.random(n) < 0.05] = pd.NaT
df["3MONTH_Date_for_3-month_follow-up"] = follow_up
for k in (1, 2):
    has = rng.random(n) < (0.05 if k == 1 else 0.01)
    reop = pd.Series(op_date + pd.to_timedelta(rng.integers(5, 300, n), unit="D"))
    df[f"Reop_{k}_Operation_date"] = reop.where(has)
    df[f"Reop_{k}_Created"] = reop.where(has)
    df[f"Reop_{k}_Operation_date_missing"] = np.where(has & (rng.random(n) < 0.1), 1, np.nan)
    comp = pd.Series(op_date + pd.to_timedelta(rng.integers(1, 200, n), unit="D"))
    df[f"Complication_{k}_Date_of_complication"] = comp.where(rng.random(n) < 0.06)

# ---------------------------------------------------------------- EQ-5D and radiology
for col in ["PREOP_EQ5D_Rörlighet", "PREOP_EQ5D_Personal_care", "PREOP_EQ5D_Common_activities",
            "PREOP_EQ5D_Pain/Discomfort", "PREOP_EQ5D_Anxiety/Depression"]:
    df[col] = blank(np.clip(np.round(2.5 + 0.5 * severity + rng.normal(0, 1, n)), 1, 5), 0.58)
df["PREOP_EQ5D_Health_today,_grading_according_to_ruler"] = blank(rng.integers(0, 101, n), 0.65)
df["PREOP_EQ5D_Health_today,_grading_with_number"] = blank(rng.integers(0, 101, n), 0.7)

df["PREOP_Radiology_base"] = blank(rng.choice([1, 2], n), 0.3)
df["PREOP_Radiological_examination_not_performed"] = blank(np.where(rng.random(n) < 0.05, 1, np.nan), 0)
df["PREOP_Radiology"] = blank(rng.choice([1, 2, 3], n, p=[.4, .4, .2]), 0.6)
df["PREOP_Evans_index"] = blank(np.round(rng.normal(0.36, 0.04, n), 2), 0.65)
df["PREOP_Evans_index_missing"] = blank(np.where(rng.random(n) < 0.1, 1, np.nan), 0)
df["PREOP_Infarcts"] = blank(rng.choice([1, 2], n), 0.65)
df["PREOP_Temporalhorn"] = blank(np.round(rng.normal(4, 1.5, n)), 0.7)
df["PREOP_Temporal_horn_missing"] = blank(np.where(rng.random(n) < 0.1, 1, np.nan), 0)
df["PREOP_Changes_in_white_substance_WMC"] = blank(rng.choice([0, 1, 2, 3], n), 0.7)
df["PREOP_Callosumvinkeln"] = blank(np.round(rng.normal(70, 15, n)), 0.7)
df["PREOP_Callosal_angle_missing"] = blank(np.where(rng.random(n) < 0.1, 1, np.nan), 0)
df["PREOP_Compressed_convexity_furrows/sulci"] = blank(rng.choice([1, 2], n), 0.65)
df["PREOP_Fissura_sylvii"] = blank(rng.choice([1, 2, 3], n), 0.68)

# ---------------------------------------------------------------- a few messy values like the real export has
df.loc[rng.integers(0, n, 3), "PREOP_Stroop_test_interference_s"] = 2060          # implausible time
df["PREOP_Taptest_volume_ml"] = df["PREOP_Taptest_volume_ml"].astype(object)
df.loc[rng.integers(0, n, 5), "PREOP_Taptest_volume_ml"] = "40-50"

out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(out) as writer:
    df.to_excel(writer, sheet_name="SPSS", index=False)
print(f"{n} dummy patients, {df.shape[1]} columns -> {out}")
