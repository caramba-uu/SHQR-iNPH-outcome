import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "scripts"))      # icp_utils is needed to load the conformal predictor

parser = argparse.ArgumentParser(description="Predict improvement with the logistic regression and the random forest.")
parser.add_argument("--input", default=HERE / "dummy_model_input.csv", help="csv with one row per patient")
parser.add_argument("--confidence", type=float, default=0.95, help="confidence of the conformal prediction set")
parser.add_argument("--output", default=HERE / "predictions.csv", help="where the predictions are written")
args = parser.parse_args()

if not 0 < args.confidence < 1:
    sys.exit("--confidence must be between 0 and 1, e.g. 0.95")

features = json.loads((HERE / "features.json").read_text())
icp = joblib.load(HERE / "icp.joblib")
baseline = joblib.load(HERE / "baseline.joblib")
labels = np.array(["No improvement", "Improvement"])

data = pd.read_csv(args.input)
missing = [c for c in features if c not in data.columns]
if missing:
    sys.exit(f"columns missing in {args.input}: {missing}")
x = data[features].to_numpy(float)

out = pd.DataFrame(index=data.index)
if "patient_id" in data:
    out["patient_id"] = data["patient_id"]

# logistic regression (age and pre-op iNPH scale)
prob = baseline.predict_proba(data[baseline.feature_names_in_])[:, 1]
out["logistic_probability_improvement"] = prob.round(3)
out["logistic_label"] = labels[baseline.predict(data[baseline.feature_names_in_]).astype(int)]

# random forest
forest = icp.nc_function.model.model
out["rf_probability_improvement"] = forest.predict_proba(x)[:, 1].round(3)
out["rf_label"] = labels[forest.predict(x).astype(int)]

# conformal prediction: a label is in the set when its p-value is above 1 - confidence
np.random.seed(42)                                  # ties between p-values are broken at random
p = icp.predict(x)
in_set = p > 1 - args.confidence
out["cp_p_no_improvement"] = p[:, 0].round(3)
out["cp_p_improvement"] = p[:, 1].round(3)
out["cp_prediction_set"] = np.select([in_set.all(axis=1), in_set[:, 1], in_set[:, 0]],
                                     ["Both", "Improvement", "No improvement"], default="Empty")
out["confidence"] = args.confidence

out.to_csv(args.output, index=False)
print(out.to_string(index=False))
print(f"\nsaved to {args.output}")
