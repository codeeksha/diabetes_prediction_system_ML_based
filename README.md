# GlucoSense-AI

Trustworthy diabetes-risk prediction on the Pima Indians Diabetes dataset (768 rows, 8 features).
Educational decision-support only — **not a medical device or diagnosis**.

## Features
1. **Explainable AI** – SHAP waterfall (per patient) and global importance (`src/explain.py`).
2. **Uncertainty detection** – flags risk near the decision boundary (0.4–0.6) or out-of-range inputs (`src/uncertainty.py`).
3. **Fairness check** – per-group accuracy / TPR / FPR / selection rate via fairlearn across age band and BMI category (`src/fairness.py`).
4. **Probability calibration** – `CalibratedClassifierCV` (sigmoid) over the full pipeline; Brier score + reliability curve (`src/calibrate.py`).
5. **Smart Health Dashboard** – Streamlit app combining all of the above (`app/streamlit_app.py`).
6. **Assessment & diet plan** – rule-based, generic suggestions with a disclaimer (`src/advice.py`).

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.train                    # CV comparison, calibration, saves models/ and reports/
pytest                                 # tests
streamlit run app/streamlit_app.py     # dashboard
```

## Method
- Zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI are treated as missing and median-imputed **inside** the sklearn Pipeline, so only training folds influence preprocessing (no leakage).
- 6 models (Logistic Regression, Decision Tree, Random Forest, SVM-RBF, KNN, Naive Bayes) compared by stratified 5-fold CV on an 80% train split; best by ROC-AUC is calibrated; the 20% test split is used once.

## Results (measured; see `reports/`)
5-fold CV on the training split (mean ± std ROC-AUC): Logistic Regression 0.843 ± 0.019 (best), SVM 0.833, KNN 0.832, Naive Bayes 0.828, Random Forest 0.827, Decision Tree 0.771. Full table: `reports/cv_results.csv`.

Held-out test set (154 rows), Logistic Regression:

| | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| Uncalibrated | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 | 0.175 |
| Calibrated | 0.701 | 0.591 | 0.481 | 0.531 | 0.812 | 0.173 |

Calibration changes Brier only marginally here because logistic regression is already well calibrated.
With 154 test rows, expect roughly ±3.5 pp noise on accuracy.

## Limitations
- Pima data is only women of Pima heritage aged 21+. **No gender fairness check is possible**; groups are small (some < 30 rows), so fairness gaps are noisy. On the test set the model under-detects diabetes in the 21–30 age band (TPR 0.33 vs 0.54–0.60 older) and in normal-BMI patients.
- Recall (~0.5) is modest; the default 0.5 threshold is not tuned for screening.
- Diet advice is generic rules, not personalised medical guidance.
