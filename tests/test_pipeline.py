import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from src.advice import assess, suggestions
from src.calibrate import calibrate
from src.fairness import age_group, bmi_category, fairness_report, sex_label
from src.preprocess import FEATURES, ROOT, age_to_code, build_pipeline, load_data, split_data
from src.uncertainty import assess_uncertainty

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "cdc_diabetes.csv").exists(), reason="run python -m src.data")


@pytest.fixture(scope="module")
def data():
    X_tr, X_te, y_tr, y_te = split_data(load_data())
    return X_tr.sample(20000, random_state=0), X_te, y_tr.loc[X_tr.sample(20000, random_state=0).index], y_te


def test_dataset_has_both_sexes_and_no_pregnancy():
    df = load_data()
    assert df.shape[0] > 250000 and set(df.Sex) == {0, 1} and "Pregnancies" not in df.columns
    assert list(df[FEATURES].columns) == FEATURES


def test_split_stratified_and_disjoint():
    X_tr, X_te, y_tr, y_te = split_data(load_data())
    assert abs(y_tr.mean() - y_te.mean()) < 0.005 and set(X_tr.index).isdisjoint(X_te.index)


def test_age_to_code():
    assert [age_to_code(a) for a in (18, 24, 25, 29, 30, 79, 80, 99)] == [1, 1, 2, 2, 3, 12, 13, 13]


def test_scaler_fit_on_train_only(data):
    X_tr, _, y_tr, _ = data
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_tr, y_tr)
    assert pipe.named_steps["scale"].mean_[FEATURES.index("BMI")] == pytest.approx(X_tr["BMI"].mean())


def test_calibration_does_not_hurt_brier(data):
    X_tr, X_te, y_tr, y_te = data
    base = build_pipeline(LogisticRegression(max_iter=500)).fit(X_tr, y_tr)
    cal = calibrate(build_pipeline(LogisticRegression(max_iter=500)), X_tr, y_tr, cv=3)
    assert brier_score_loss(y_te, cal.predict_proba(X_te)[:, 1]) <= brier_score_loss(y_te, base.predict_proba(X_te)[:, 1]) + 0.005


def test_uncertainty():
    ok = {"BMI": 28}
    assert not assess_uncertainty(0.6, ok, threshold=0.12).uncertain
    assert assess_uncertainty(0.13, ok, threshold=0.12).uncertain
    assert assess_uncertainty(0.6, {"BMI": 200}, threshold=0.12).uncertain


def test_fairness_groups_and_report(data):
    _, X_te, _, y_te = data
    assert set(sex_label([0, 1])) == {"Female", "Male"}
    assert age_group([1, 6, 12]).tolist() == ["18-39", "40-59", "60+"]
    assert bmi_category([22.0, 27.0, 35.0]).tolist() == ["Normal (<25)", "Overweight (25-30)", "Obese (30+)"]
    rep = fairness_report(y_te.values, np.zeros(len(y_te), dtype=int), X_te)
    assert set(rep) == {"Sex", "Age group", "BMI category"} and set(rep["Sex"][0].index) == {"Male", "Female"}


def test_advice():
    row = {"BMI": 33, "HighBP": 1, "Smoker": 1, "PhysActivity": 0, "Fruits": 0, "Veggies": 1}
    assert {s for _, s, _ in assess(row)} >= {"high", "watch"}
    s = suggestions(row, 0.4, 0.12)
    assert any("HbA1c" in x for x in s["lifestyle"]) and "not a medical" in s["disclaimer"]


@pytest.mark.skipif(not (ROOT / "models" / "model.joblib").exists(), reason="run src.train first")
def test_saved_model_predicts():
    b = joblib.load(ROOT / "models" / "model.joblib")
    X = pd.DataFrame([dict.fromkeys(FEATURES, 0) | {"BMI": 28, "Age": 6, "GenHlth": 3, "Education": 4, "Income": 6}])[FEATURES]
    assert 0 <= b["model"].predict_proba(X)[0, 1] <= 1 and 0 < b["threshold"] < 1


@pytest.mark.skipif(not (ROOT / "models" / "uti_model.joblib").exists(), reason="run src.uti first")
def test_uti_model_female_only_features():
    from src.uti import UTI_FEATURES
    b = joblib.load(ROOT / "models" / "uti_model.joblib")
    X = pd.DataFrame([dict.fromkeys(UTI_FEATURES, 0) | {"age": 60}])[UTI_FEATURES]
    assert 0 <= b["model"].predict_proba(X)[0, 1] <= 1 and "GENDER" not in UTI_FEATURES
