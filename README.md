# GlucoSense-AI

Explainable, calibrated diabetes-risk prediction for men and women (CDC Diabetes Health Indicators, 253,680 survey respondents), with a gender-first web flow. UTI risk assessment for women is a placeholder for the next release.
Educational decision-support only — **not a medical device or diagnosis**.

## User flow (Flask)
```
Welcome → Choose gender
  Male   → Diabetes Risk Assessment → Male input form → Diabetes Risk Prediction
  Female → Female Health Assessment → Diabetes Risk Assessment → Diabetes input form → Diabetes Risk Prediction ─┐
                                    → UTI Risk Assessment (coming soon) ──────────────────────────────────────┴→ Female Results Page
```
Gender is stored in the session and fed to the model as `Sex`; pages for the other gender redirect back to the gender choice.
The CDC dataset has no pregnancy field, so no pregnancy question is asked.

## Features
Explainable AI (SHAP waterfall per person, global importance) · uncertainty flag (near threshold / implausible input) · fairness report by sex, age group, BMI category · probability calibration (sigmoid) · health assessment + diet/lifestyle suggestions · model-performance page (`/about-model`).

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data          # downloads CDC data (UTI Dryad files must be placed manually, see below)
python -m src.train         # CV comparison, calibration, threshold, fairness, SHAP -> models/ reports/
pytest
python -m app.app           # http://localhost:5000
```

## Method
- 21 survey features (`Sex`, `Age` bucket, BMI, blood pressure/cholesterol history, lifestyle, general health, education, income). Age in years is converted to the BRFSS 13-level code in the form.
- 80/20 stratified split. 5 models compared with 3-fold CV on the training split (best by ROC-AUC); the best is calibrated, then a decision threshold is chosen on a separate validation split using F2 (recall weighted twice precision), because only ~14% of respondents are positive. The test set is used once.

## Results (held-out test set, 50,736 rows, 13.9% positive; measured, see `reports/`)
CV ROC-AUC: Gradient Boosting 0.830 (best), Random Forest 0.827, Logistic Regression 0.823, Decision Tree 0.812, Naive Bayes 0.785.

| Gradient Boosting, calibrated | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Threshold 0.5 | 0.865 | 0.559 | 0.158 | 0.246 | 0.827 | 0.424 | 0.097 |
| Tuned threshold 0.115 (used by the app) | 0.688 | 0.287 | 0.838 | 0.428 | 0.827 | 0.424 | 0.097 |

At 0.5 the model misses 84% of diabetic cases, so the app flags risk at 11.5%: it catches 84% of cases at the cost of many false alarms (precision 0.29). Calibration leaves Brier essentially unchanged (boosting was already well calibrated).

Fairness at the tuned threshold: recall 0.82 (female) vs 0.85 (male); recall rises steeply with age (0.42 for 18-39, 0.77 for 40-59, 0.89 for 60+) and BMI (0.56 normal, 0.92 obese), with false-positive rates rising the same way.

## Limitations
- Self-reported US survey data (BRFSS 2014), no glucose/HbA1c; the model estimates risk from lifestyle and history, not a diagnosis. Target includes prediabetes.
- Younger and normal-BMI people are detected less often (see fairness above).
- **UTI model not built yet.** The Dryad dataset (doi:10.5061/dryad.6djh9w107) is 301,932 *hospital admissions* of both sexes with ICD-10 history, labs and antibiotic data; a female-only model must use only columns a form can collect. Dryad blocks scripted download (HTTP 403): download `UTIEntryModel2017to2018Dataset.xlsx` and its readme in a browser into `data/uti/`.
