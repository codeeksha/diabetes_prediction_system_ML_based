"""UTI risk model (female admissions only). Dryad doi:10.5061/dryad.6djh9w107.

NOTE: the target is "UTI detected during a hospital admission", so this predicts in-hospital UTI risk
from history that a person can report -- not symptoms of a community UTI. Run: python -m src.uti
"""
import json

import joblib
import pandas as pd
from fairlearn.metrics import MetricFrame, false_positive_rate, selection_rate, true_positive_rate
from sklearn.metrics import accuracy_score

from .calibrate import calibrate, reliability_plot
from .evaluate import classification_metrics
from .explain import explain, global_importance, make_explainer, summary_plot
from .preprocess import RANDOM_STATE, ROOT, build_pipeline
from .train import MODELS, SCORING, choose_threshold

UTI_DIR = ROOT / "data" / "uti"
XLSX = UTI_DIR / "UTIEntryModel2017to2018Dataset.xlsx"
CSV = UTI_DIR / "uti_all.csv"
TARGET = "TARGET_UTI_ENTRY"
UTI_BETA = 1.0  # F1: precision is poor on this data, so balance it against recall (diabetes uses F2)
# Only inputs a person can answer; hospital id / department are site-specific and are excluded.
UTI_FEATURES = ["age", "acute_admission", "readmission", "ICD10_COPD", "ICD10_urinary_retention",
                "ICD10_neurological_disease", "previous_HAI_UTI", "previous_CAI_UTI", "Previous_IUC"]


def load_female() -> pd.DataFrame:
    if not CSV.exists():
        pd.read_excel(XLSX).to_csv(CSV, index=False)
    df = pd.read_csv(CSV)
    df = df[df.GENDER == "F"].copy()
    df["acute_admission"] = (df.ADMISSION_TYPE == "Acute").astype(int)
    return df


def age_band(age):
    return pd.cut(pd.Series(age), [-1, 39, 64, 200], labels=["<40", "40-64", "65+"]).astype(str)


def fairness(y_true, y_pred, X) -> dict:
    metrics = {"accuracy": accuracy_score, "TPR (recall)": true_positive_rate,
               "FPR": false_positive_rate, "selection rate": selection_rate}
    groups = age_band(X["age"].values)
    mf = MetricFrame(metrics=metrics, y_true=y_true, y_pred=y_pred, sensitive_features=groups.values)
    by = mf.by_group.copy()
    by.index.name = None
    by.insert(0, "n", pd.Series(groups.values).value_counts().reindex(by.index).astype(int).values)
    return {"Age band": {"by_group": by.reset_index().rename(columns={"index": "group"}).to_dict("records"),
                         "gap": mf.difference().to_dict()}}


def main():
    from sklearn.model_selection import StratifiedKFold, cross_validate
    reports, models_dir = ROOT / "reports", ROOT / "models"
    df = load_female()
    tr, va, te = (df[df.partition == p] for p in ("Train", "Validate", "Test"))
    print(f"female rows: train {len(tr)}, validate {len(va)}, test {len(te)}; UTI rate {df[TARGET].mean():.3f}")

    cv = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in MODELS.items():
        res = cross_validate(build_pipeline(model), tr[UTI_FEATURES], tr[TARGET], cv=cv, scoring=SCORING)
        row = {"model": name}
        for m in SCORING:
            row[f"{m}_mean"], row[f"{m}_std"] = res[f"test_{m}"].mean(), res[f"test_{m}"].std()
        rows.append(row)
    cvt = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)
    cvt.to_csv(reports / "uti_cv_results.csv", index=False)
    best = cvt.iloc[0]["model"]
    print(cvt[["model", "accuracy_mean", "recall_mean", "roc_auc_mean", "average_precision_mean"]].round(3).to_string(index=False),
          f"\nBest: {best}")

    base = build_pipeline(MODELS[best]).fit(tr[UTI_FEATURES], tr[TARGET])
    cal = calibrate(build_pipeline(MODELS[best]), tr[UTI_FEATURES], tr[TARGET], cv=3)
    thr = choose_threshold(va[TARGET], cal.predict_proba(va[UTI_FEATURES])[:, 1], beta=UTI_BETA)
    p_raw, p_cal = base.predict_proba(te[UTI_FEATURES])[:, 1], cal.predict_proba(te[UTI_FEATURES])[:, 1]
    metrics = {
        "best_model": best, "threshold": thr, "threshold_beta": UTI_BETA, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "positive_rate_test": float(te[TARGET].mean()),
        "test_uncalibrated_at_0.5": classification_metrics(te[TARGET], p_raw, 0.5),
        "test_calibrated_at_0.5": classification_metrics(te[TARGET], p_cal, 0.5),
        "test_calibrated_at_threshold": classification_metrics(te[TARGET], p_cal, thr),
    }
    (reports / "uti_metrics.json").write_text(json.dumps(metrics, indent=2))
    (reports / "uti_fairness.json").write_text(json.dumps(
        fairness(te[TARGET].values, (p_cal >= thr).astype(int), te), indent=2, default=float))
    reliability_plot(te[TARGET], p_raw, p_cal, reports / "uti_reliability.png", bins=10)
    joblib.dump({"model": cal, "threshold": thr}, models_dir / "uti_model.joblib", compress=3)
    bg = tr[UTI_FEATURES].sample(200, random_state=0)
    bg.to_csv(models_dir / "uti_background.csv", index=False)
    ex = explain(make_explainer(cal, bg, 100, UTI_FEATURES), te[UTI_FEATURES].sample(200, random_state=1), UTI_FEATURES)
    summary_plot(ex, reports / "uti_shap_summary.png")
    global_importance(ex).to_json(reports / "uti_shap_importance.json")
    print(json.dumps({k: metrics[k] for k in ("threshold", "test_calibrated_at_0.5", "test_calibrated_at_threshold")}, indent=2))
    print(global_importance(ex).round(4).to_dict())


if __name__ == "__main__":
    main()
