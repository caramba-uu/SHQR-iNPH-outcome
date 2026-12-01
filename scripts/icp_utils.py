import numpy as np
from sklearn.ensemble import RandomForestClassifier
from nonconformist.icp import IcpClassifier
from nonconformist.nc import ClassifierNc, MarginErrFunc
from nonconformist.base import ClassifierAdapter


# One calibration pool for all patients (standard ICP). nonconformist's own default is a lambda defined inside the
# class, which can't be saved with joblib, so this named function is used instead. No docstring on purpose: with the
# same bytecode as nonconformist's default, nonconformist treats it as "not conditional".
def no_condition(x):
    return 0


def mondrian(x):
    """Condition for Mondrian calibration: x is (features, label), so patients are grouped by their label.
    Must live in a module (not the notebook), otherwise a saved model can't be loaded again."""
    return x[1]


class IcpClassifierFixed(IcpClassifier):
    """nonconformist's IcpClassifier with its p-value calculation fixed for numpy >= 2.
    The original adds n_eq * np.random.uniform(0, 1, 1) (an array) to one cell, which numpy 2 refuses."""

    def predict(self, x, significance=None):
        n = x.shape[0]
        p = np.zeros((n, self.classes.size))
        for i, c in enumerate(self.classes):
            # score of every test patient if its label were c
            test_scores = self.nc_function.score(x, np.full(n, c, dtype=self.classes.dtype))
            for j, score in enumerate(test_scores):
                cal_scores = self.cal_scores[self.condition((x[j, :], c))][::-1]   # calibration scores of class c, ascending
                n_cal = cal_scores.size
                n_greater = n_cal - np.searchsorted(cal_scores, score, "right")
                n_equal = np.searchsorted(cal_scores, score, "right") - np.searchsorted(cal_scores, score, "left") + 1
                tie = np.random.uniform(0, 1) if self.smoothing else 1.0           # smoothing breaks ties at random
                p[j, i] = (n_greater + n_equal * tie) / (n_cal + 1)
        return p > significance if significance is not None else p


def build_icp(n_estimators=500, min_samples_leaf=5, max_features="sqrt", max_depth=None,
              class_weight="balanced", random_state=42, mondrian_calibration=True, **rf_kwargs):
    """Untrained random forest wrapped in an ICP with the margin nonconformity score.
    mondrian_calibration=True: calibration per class (error rate valid within each class);
    False: one calibration pool (error rate valid only on average over all patients).
    Any other RandomForestClassifier argument (e.g. criterion, max_samples) can be passed as well."""
    rf = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features=max_features,
                                max_depth=max_depth, class_weight=class_weight, n_jobs=-1, random_state=random_state,
                                **rf_kwargs)
    condition = mondrian if mondrian_calibration else no_condition
    return IcpClassifierFixed(ClassifierNc(ClassifierAdapter(rf), MarginErrFunc()), condition=condition)


def train_icp(icp, train_df, calib_df, features, label):
    """Train the forest on the training set, then calibrate on the calibration set."""
    icp.fit(train_df[features].values, train_df[label].astype(int).values)
    icp.calibrate(calib_df[features].values, calib_df[label].astype(int).values)
    return icp


def cp_set_labels(pred_bool):
    """Prediction sets (n x 2 True/False: class in the set?) -> one code per patient:
    0 = only class 0, 1 = only class 1, 2 = both classes, 3 = empty set."""
    pred_bool = np.asarray(pred_bool, dtype=bool)
    in_0, in_1 = pred_bool[:, 0], pred_bool[:, 1]
    out = np.full(len(pred_bool), 3)
    out[in_0 & ~in_1] = 0
    out[~in_0 & in_1] = 1
    out[in_0 & in_1] = 2
    return out
