"""Subgroup performance (fairlearn) by sex, age group and BMI category."""
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
from sklearn.metrics import accuracy_score


def sex_label(sex):
    return pd.Series(sex).map({1: "Male", 0: "Female"}).astype(str)


def age_group(age_code):
    return pd.cut(pd.Series(age_code), [0, 4, 8, 13], labels=["18-39", "40-59", "60+"]).astype(str)


def bmi_category(bmi):
    return pd.cut(pd.Series(bmi), [0, 25, 30, 200], labels=["Normal (<25)", "Overweight (25-30)", "Obese (30+)"],
                  right=False).astype(str)


def fairness_report(y_true, y_pred, X: pd.DataFrame) -> dict:
    """Returns {group_name: (per-group DataFrame, max-min gap Series)}."""
    metrics = {"accuracy": accuracy_score, "TPR (recall)": true_positive_rate,
               "FPR": false_positive_rate, "selection rate": selection_rate}
    out = {}
    for name, groups in (("Sex", sex_label(X["Sex"].values)), ("Age group", age_group(X["Age"].values)),
                         ("BMI category", bmi_category(X["BMI"].values))):
        mf = MetricFrame(metrics=metrics, y_true=y_true, y_pred=y_pred, sensitive_features=groups.values)
        by = mf.by_group.copy()
        by.index.name = None
        by.insert(0, "n", pd.Series(groups.values).value_counts().reindex(by.index).astype(int).values)
        out[name] = (by, mf.difference())
    return out
