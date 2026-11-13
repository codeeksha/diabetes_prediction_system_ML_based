"""Compare models with stratified CV, calibrate the best, pick a decision threshold on a validation split,
then evaluate once on the held-out test set."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from .calibrate import calibrate, reliability_plot
from .evaluate import classification_metrics
from .explain import explain, global_importance, make_explainer, summary_plot
from .fairness import fairness_report
from .preprocess import FEATURES, RANDOM_STATE, ROOT, build_pipeline, load_data, split_data

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=30,
                                            n_jobs=-1, random_state=RANDOM_STATE),
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=RANDOM_STATE),
    "Naive Bayes": GaussianNB(),
}
SCORING = ["accuracy", "precision", "recall", "roc_auc", "average_precision"]
BETA = 2.0  # screening: weight recall twice as much as precision when choosing the threshold


def choose_threshold(y_val, p_val, beta: float = BETA) -> float:
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f = (1 + beta**2) * prec[:-1] * rec[:-1] / np.maximum(beta**2 * prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f))])


def main():
    reports, models_dir = ROOT / "reports", ROOT / "models"
    reports.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test = split_data(load_data())
    cv = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    for name, model in MODELS.items():
        res = cross_validate(build_pipeline(model), X_train, y_train, cv=cv, scoring=SCORING)
        row = {"model": name}
        for m in SCORING:
            row[f"{m}_mean"], row[f"{m}_std"] = res[f"test_{m}"].mean(), res[f"test_{m}"].std()
        rows.append(row)
        print(f"  {name}: ROC-AUC {row['roc_auc_mean']:.3f}", flush=True)
    cv_table = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)
    cv_table.to_csv(reports / "cv_results.csv", index=False)
    best = cv_table.iloc[0]["model"]
    print(cv_table[["model", "accuracy_mean", "recall_mean", "roc_auc_mean", "average_precision_mean"]]
          .round(3).to_string(index=False), f"\nBest by CV ROC-AUC: {best}")

    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.15,
                                                  stratify=y_train, random_state=RANDOM_STATE)
    base = build_pipeline(MODELS[best]).fit(X_fit, y_fit)
    calibrated = calibrate(build_pipeline(MODELS[best]), X_fit, y_fit, cv=3)
    threshold = choose_threshold(y_val, calibrated.predict_proba(X_val)[:, 1])

    p_raw = base.predict_proba(X_test)[:, 1]
    p_cal = calibrated.predict_proba(X_test)[:, 1]
    metrics = {
        "best_model": best, "threshold": threshold, "threshold_beta": BETA,
        "n_fit": len(X_fit), "n_val": len(X_val), "n_test": len(X_test),
        "positive_rate_test": float(y_test.mean()),
        "test_uncalibrated_at_0.5": classification_metrics(y_test, p_raw, 0.5),
        "test_calibrated_at_0.5": classification_metrics(y_test, p_cal, 0.5),
        "test_calibrated_at_threshold": classification_metrics(y_test, p_cal, threshold),
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    reliability_plot(y_test, p_raw, p_cal, reports / "reliability.png", bins=10)

    pred = (p_cal >= threshold).astype(int)
    fair = {k: {"by_group": by.reset_index().rename(columns={"index": "group"}).to_dict("records"),
                "gap": gap.to_dict()} for k, (by, gap) in fairness_report(y_test.values, pred, X_test).items()}
    (reports / "fairness.json").write_text(json.dumps(fair, indent=2, default=float))

    joblib.dump({"model": calibrated, "threshold": threshold}, models_dir / "model.joblib", compress=3)
    bg = X_fit.sample(200, random_state=0)
    bg.to_csv(models_dir / "background.csv", index=False)
    ex = explain(make_explainer(calibrated, bg, 100), X_test.sample(200, random_state=1))
    summary_plot(ex, reports / "shap_summary.png")
    global_importance(ex).to_json(reports / "shap_importance.json")
    print(json.dumps({k: v for k, v in metrics.items() if k.startswith("test_calibrated_at_t") or k == "threshold"}, indent=2))


if __name__ == "__main__":
    main()
