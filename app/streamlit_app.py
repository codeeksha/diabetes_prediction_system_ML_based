"""Smart Health Dashboard: run with `streamlit run app/streamlit_app.py`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.advice import DISCLAIMER, assess, suggestions
from src.explain import explain, global_importance, make_explainer, waterfall_figure
from src.fairness import fairness_report
from src.preprocess import FEATURES
from src.uncertainty import assess_uncertainty

st.set_page_config(page_title="GlucoSense-AI", page_icon="🩺", layout="wide")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "models" / "model.joblib")
    train = pd.read_csv(ROOT / "models" / "train.csv")
    test = pd.read_csv(ROOT / "models" / "test.csv")
    return model, train, test, make_explainer(model, train)


try:
    model, train, test, explainer = load()
except FileNotFoundError:
    st.error("Model not found. Run `python -m src.train` first.")
    st.stop()

st.title("🩺 GlucoSense-AI — Smart Health Dashboard")
st.warning(DISCLAIMER)

with st.sidebar:
    st.header("Patient inputs")
    row = {
        "Pregnancies": st.number_input("Pregnancies", 0, 20, 2),
        "Glucose": st.number_input("Glucose (mg/dL)", 0, 300, 120),
        "BloodPressure": st.number_input("Diastolic BP (mmHg)", 0, 140, 70),
        "SkinThickness": st.number_input("Skin thickness (mm, 0 = unknown)", 0, 100, 20),
        "Insulin": st.number_input("Insulin (µU/mL, 0 = unknown)", 0, 900, 0),
        "BMI": st.number_input("BMI", 0.0, 70.0, 28.0, step=0.1),
        "DiabetesPedigreeFunction": st.number_input("Diabetes pedigree function", 0.0, 2.5, 0.4, step=0.01),
        "Age": st.number_input("Age", 18, 100, 35),
    }
    st.caption("Zero in Glucose/BP/Skin/Insulin/BMI is treated as *missing* and imputed.")

X = pd.DataFrame([row])[FEATURES]
p = float(model.predict_proba(X)[0, 1])
unc = assess_uncertainty(p, row)

tab1, tab2, tab3, tab4 = st.tabs(["Risk & explanation", "Health assessment & diet", "Fairness", "Model performance"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Calibrated diabetes risk", f"{p:.0%}")
    c2.metric("Prediction", "Higher risk" if p >= 0.5 else "Lower risk")
    c3.metric("Confidence", f"{unc.confidence:.0%}")
    if unc.uncertain:
        st.warning("⚠️ Uncertain prediction — consult a clinician.\n\n" + "\n".join(f"- {r}" for r in unc.reasons))
    else:
        st.success("Prediction is well away from the decision boundary.")
    st.subheader("Why this prediction? (SHAP)")
    ex = explain(explainer, X)
    st.pyplot(waterfall_figure(ex[0]))
    st.caption("Red pushes risk up, blue pushes it down (change in predicted probability).")

with tab2:
    st.subheader("Assessment")
    icons = {"good": "🟢", "watch": "🟡", "high": "🔴"}
    for label, status, note in assess(row):
        st.write(f"{icons[status]} **{label}** — {note}")
    s = suggestions(row, p)
    c1, c2 = st.columns(2)
    c1.subheader("Diet suggestions")
    for d in s["diet"]:
        c1.write(f"- {d}")
    c2.subheader("Lifestyle")
    for l in s["lifestyle"]:
        c2.write(f"- {l}")

with tab3:
    st.subheader("Performance across groups (held-out test set)")
    y = test["Outcome"]
    pred = (model.predict_proba(test[FEATURES])[:, 1] >= 0.5).astype(int)
    for name, (by, gap) in fairness_report(y, pred, test[FEATURES]).items():
        st.markdown(f"**{name}**")
        st.dataframe(by.round(3))
        st.caption("Max-min gap: " + ", ".join(f"{k} {v:.2f}" for k, v in gap.items()))
    st.info("Pima data has no gender field and covers only women of Pima heritage aged 21+; "
            "fairness is checked over age and BMI groups. Small groups give noisy estimates.")

with tab4:
    import json
    m = json.loads((ROOT / "reports" / "metrics.json").read_text())
    st.write(f"Best model by 5-fold CV ROC-AUC: **{m['best_model']}**")
    st.dataframe(pd.DataFrame({"uncalibrated": m["test_uncalibrated"], "calibrated": m["test_calibrated"]})
                 .drop("confusion_matrix").round(3))
    st.image(str(ROOT / "reports" / "reliability.png"))
    st.subheader("Global feature importance (mean |SHAP|)")
    st.bar_chart(global_importance(explain(explainer, test[FEATURES].head(100))))
    st.subheader("Cross-validation results")
    st.dataframe(pd.read_csv(ROOT / "reports" / "cv_results.csv").round(3))
