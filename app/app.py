"""GlucoSense-AI Flask app. Run: python -m app.app  (http://localhost:5000)"""
import base64
import io
import json
import os
import threading
from functools import wraps

import joblib
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, session, url_for

from src.advice import DISCLAIMER, assess, suggestions
from src.explain import explain, make_explainer, waterfall_figure
from src.preprocess import FEATURES, ROOT, SEX_CODE, age_to_code
from src.uti import UTI_FEATURES
from src.uti_advice import uti_assess, uti_suggestions
from src.uncertainty import assess_uncertainty

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")
_plot_lock = threading.Lock()
_state = {}

YESNO = [(1, "Yes"), (0, "No")]
# (name, label, kind, options/range, default, help). kind: yesno | number | select
FIELDS = [
    ("Age", "Age (years)", "number", (18, 100, 1), 40, ""),
    ("BMI", "BMI", "number", (12, 70, 0.1), 27.0, "Weight (kg) / height (m)²"),
    ("HighBP", "Told you have high blood pressure?", "yesno", YESNO, 0, ""),
    ("HighChol", "Told you have high cholesterol?", "yesno", YESNO, 0, ""),
    ("CholCheck", "Cholesterol checked in the last 5 years?", "yesno", YESNO, 1, ""),
    ("Smoker", "Smoked at least 100 cigarettes in your life?", "yesno", YESNO, 0, ""),
    ("Stroke", "Ever had a stroke?", "yesno", YESNO, 0, ""),
    ("HeartDiseaseorAttack", "Coronary heart disease or heart attack?", "yesno", YESNO, 0, ""),
    ("PhysActivity", "Any physical activity in the past 30 days (not job)?", "yesno", YESNO, 1, ""),
    ("Fruits", "Eat fruit at least once a day?", "yesno", YESNO, 1, ""),
    ("Veggies", "Eat vegetables at least once a day?", "yesno", YESNO, 1, ""),
    ("HvyAlcoholConsump", "Heavy drinker? (men >14, women >7 drinks/week)", "yesno", YESNO, 0, ""),
    ("AnyHealthcare", "Have any health-care coverage?", "yesno", YESNO, 1, ""),
    ("NoDocbcCost", "Skipped a doctor visit in the past year because of cost?", "yesno", YESNO, 0, ""),
    ("GenHlth", "General health", "select", [(1, "Excellent"), (2, "Very good"), (3, "Good"), (4, "Fair"), (5, "Poor")], 3, ""),
    ("MentHlth", "Days of poor mental health (past 30)", "number", (0, 30, 1), 0, ""),
    ("PhysHlth", "Days of poor physical health (past 30)", "number", (0, 30, 1), 0, ""),
    ("DiffWalk", "Serious difficulty walking or climbing stairs?", "yesno", YESNO, 0, ""),
    ("Education", "Education level", "select", [(1, "Never attended / kindergarten"), (2, "Grades 1-8"), (3, "Grades 9-11"),
                                                (4, "High-school graduate"), (5, "Some college"), (6, "College graduate")], 4, ""),
    ("Income", "Annual household income (US$)", "select", [(1, "< 10k"), (2, "10-15k"), (3, "15-20k"), (4, "20-25k"),
                                                           (5, "25-35k"), (6, "35-50k"), (7, "50-75k"), (8, "75k+")], 6, ""),
]


YN = YESNO
UTI_FIELDS = [
    ("age", "Age (years)", "number", (18, 110, 1), 45, ""),
    ("acute_admission", "Type of hospital admission", "select", [(1, "Acute / emergency"), (0, "Planned")], 1, "Risk is for a hospital stay"),
    ("readmission", "Re-admitted to hospital recently?", "yesno", YN, 0, ""),
    ("ICD10_COPD", "Diagnosed with COPD (chronic lung disease)?", "yesno", YN, 0, ""),
    ("ICD10_urinary_retention", "History of urinary retention (trouble emptying the bladder)?", "yesno", YN, 0, ""),
    ("ICD10_neurological_disease", "Diagnosed neurological disease (e.g. stroke, MS, Parkinson's)?", "yesno", YN, 0, ""),
    ("previous_HAI_UTI", "Number of past UTIs caught in hospital", "number", (0, 10, 1), 0, ""),
    ("previous_CAI_UTI", "Number of past UTIs caught outside hospital", "number", (0, 30, 1), 0, ""),
    ("Previous_IUC", "Number of past indwelling urinary catheters", "number", (0, 20, 1), 0, ""),
]


def get_state():
    if not _state:
        bundle = joblib.load(ROOT / "models" / "model.joblib")
        bg = pd.read_csv(ROOT / "models" / "background.csv")
        ub = joblib.load(ROOT / "models" / "uti_model.joblib")
        ubg = pd.read_csv(ROOT / "models" / "uti_background.csv")
        _state.update(model=bundle["model"], threshold=bundle["threshold"],
                      explainer=make_explainer(bundle["model"], bg, 100),
                      uti_model=ub["model"], uti_threshold=ub["threshold"],
                      uti_explainer=make_explainer(ub["model"], ubg, 100, UTI_FEATURES))
    return _state


def parse_form(form, fields=FIELDS):
    """Validate and convert posted fields. Returns (values dict, errors list)."""
    vals, errors = {}, []
    for name, label, kind, spec, _, _ in fields:
        raw = form.get(name, "").strip()
        try:
            v = float(raw)
        except ValueError:
            errors.append(f"{label}: enter a number.")
            continue
        if kind == "number":
            lo, hi, _step = spec
            if not lo <= v <= hi:
                errors.append(f"{label}: must be between {lo} and {hi}.")
        elif v not in {o[0] for o in spec}:
            errors.append(f"{label}: choose a valid option.")
        vals[name] = v
    return vals, errors


def _package(p, thr, unc, ex_row, assessment, advice):
    with _plot_lock:
        fig = waterfall_figure(ex_row)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
    return {
        "risk": p, "threshold": thr, "high": p >= thr, "uncertain": unc.uncertain,
        "reasons": unc.reasons, "confidence": unc.confidence,
        "shap_png": base64.b64encode(buf.getvalue()).decode(),
        "assessment": assessment, "advice": advice,
    }


def predict(gender: str, vals: dict) -> dict:
    st = get_state()
    row = dict(vals)
    row["Age"] = age_to_code(vals["Age"])
    row["Sex"] = SEX_CODE[gender]
    X = pd.DataFrame([row])[FEATURES]
    p = float(st["model"].predict_proba(X)[0, 1])
    thr = st["threshold"]
    ex = explain(st["explainer"], X)
    return _package(p, thr, assess_uncertainty(p, row, thr), ex[0], assess(vals), suggestions(vals, p, thr))


def predict_uti(vals: dict) -> dict:
    st = get_state()
    X = pd.DataFrame([vals])[UTI_FEATURES]
    p = float(st["uti_model"].predict_proba(X)[0, 1])
    thr = st["uti_threshold"]
    ex = explain(st["uti_explainer"], X, UTI_FEATURES)
    return _package(p, thr, assess_uncertainty(p, vals, thr), ex[0], uti_assess(vals), uti_suggestions(vals, p, thr))


def needs_gender(g):
    def deco(fn):
        @wraps(fn)
        def wrapper(*a, **kw):
            if session.get("gender") != g:
                return redirect(url_for("gender"))
            return fn(*a, **kw)
        return wrapper
    return deco


@app.context_processor
def inject():
    return {"disclaimer": DISCLAIMER, "gender": session.get("gender")}


@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/gender", methods=["GET", "POST"])
def gender():
    if request.method == "POST":
        g = request.form.get("gender")
        if g not in SEX_CODE:
            abort(400)
        session.clear()
        session["gender"] = g
        return redirect(url_for(f"{g}_assessment"))
    return render_template("gender.html")


# ---- Male path: Diabetes Risk Assessment -> Male Input Form -> Diabetes Risk Prediction
@app.route("/male/assessment")
@needs_gender("male")
def male_assessment():
    return render_template("assessment_male.html")


@app.route("/male/form", methods=["GET", "POST"])
@needs_gender("male")
def male_form():
    return handle_form("male", "male_result")


@app.route("/male/result")
@needs_gender("male")
def male_result():
    if "inputs" not in session:
        return redirect(url_for("male_form"))
    return render_template("result.html", r=predict("male", session["inputs"]), next_url=None)


# ---- Female path: Female Health Assessment -> Diabetes | UTI -> ... -> Female Results Page
@app.route("/female/assessment")
@needs_gender("female")
def female_assessment():
    return render_template("assessment_female.html", done_diabetes="inputs" in session, done_uti="uti_inputs" in session)


@app.route("/female/diabetes/form", methods=["GET", "POST"])
@needs_gender("female")
def female_diabetes_form():
    return handle_form("female", "female_diabetes_result")


@app.route("/female/diabetes/result")
@needs_gender("female")
def female_diabetes_result():
    if "inputs" not in session:
        return redirect(url_for("female_diabetes_form"))
    return render_template("result.html", r=predict("female", session["inputs"]),
                           next_url=url_for("female_results"))


@app.route("/female/uti")
@needs_gender("female")
def female_uti():
    return render_template("uti.html")


@app.route("/female/uti/form", methods=["GET", "POST"])
@needs_gender("female")
def female_uti_form():
    values, errors = {}, []
    if request.method == "POST":
        values, errors = parse_form(request.form, UTI_FIELDS)
        if not errors:
            session["uti_inputs"] = values
            return redirect(url_for("female_uti_result"))
    elif "uti_inputs" in session:
        values = session["uti_inputs"]
    return render_template("form.html", fields=UTI_FIELDS, values=values, errors=errors, g="female",
                           title="UTI input form", back_url=url_for("female_uti"))


@app.route("/female/uti/result")
@needs_gender("female")
def female_uti_result():
    if "uti_inputs" not in session:
        return redirect(url_for("female_uti_form"))
    return render_template("result.html", r=predict_uti(session["uti_inputs"]), title="UTI Risk Prediction",
                           what="UTI during a hospital stay", next_url=url_for("female_results"))


@app.route("/female/results")
@needs_gender("female")
def female_results():
    r = predict("female", session["inputs"]) if "inputs" in session else None
    u = predict_uti(session["uti_inputs"]) if "uti_inputs" in session else None
    return render_template("female_results.html", r=r, u=u)


def handle_form(g, result_endpoint):
    values, errors = {}, []
    if request.method == "POST":
        values, errors = parse_form(request.form)
        if not errors:
            session["inputs"] = values
            return redirect(url_for(result_endpoint))
    elif "inputs" in session:
        values = session["inputs"]
    return render_template("form.html", fields=FIELDS, values=values, errors=errors, g=g,
                           title=f"{'Male' if g == 'male' else 'Female'} input form — Diabetes",
                           back_url=url_for(g + "_assessment"))


@app.route("/about-model")
def about_model():
    rep = ROOT / "reports"
    metrics = json.loads((rep / "metrics.json").read_text())
    fairness = json.loads((rep / "fairness.json").read_text())
    cv = pd.read_csv(rep / "cv_results.csv").round(3).to_dict("records")
    um = json.loads((rep / "uti_metrics.json").read_text())
    return render_template("about.html", m=metrics, fairness=fairness, cv=cv, um=um,
                           ufair=json.loads((rep / "uti_fairness.json").read_text()),
                           ucv=pd.read_csv(rep / "uti_cv_results.csv").round(3).to_dict("records"))


@app.route("/reports/<path:name>")
def report_file(name):
    from flask import send_from_directory
    if not name.endswith(".png"):
        abort(404)
    return send_from_directory(ROOT / "reports", name)


if __name__ == "__main__":
    get_state()
    app.run(debug=False, port=int(os.environ.get("PORT", 5000)))
