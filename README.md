# GlucoSense-AI

Explainable, calibrated diabetes-risk prediction for men and women (CDC Diabetes Health Indicators, 253,680 survey respondents), with a gender-first web flow, plus a separate female-only UTI risk model.
Educational decision-support only — **not a medical device or diagnosis**.

## User flow (Flask)
```
Welcome → Choose gender
  Male   → Diabetes Risk Assessment → Male input form → Diabetes Risk Prediction
  Female → Female Health Assessment → Diabetes Risk Assessment → Diabetes input form → Diabetes Risk Prediction ─┐
                                    → UTI Risk Assessment → UTI input form → UTI Risk Prediction ───────────────┴→ Female Results Page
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
python -m src.train         # diabetes: CV comparison, calibration, threshold, fairness, SHAP -> models/ reports/
python -m src.uti           # UTI model (needs data/uti/UTIEntryModel2017to2018Dataset.xlsx)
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

## UTI model (women)
Dryad dataset doi:10.5061/dryad.6djh9w107 (CC0): 301,932 admissions to 4 Danish hospitals, 2017-04/2018. Only the 162,558 **female** admissions are used, with the dataset's own train/validate/test partitions (91,925 / 61,230 / 9,403). The target is **a UTI detected during the hospital stay**, so the app estimates in-hospital UTI risk from history, not symptoms.
Inputs (9): age, acute vs planned admission, readmission, COPD, urinary retention, neurological disease, and counts of past hospital-acquired UTIs, community UTIs and urinary catheters. Hospital and department IDs are excluded (site-specific). Best model by CV ROC-AUC: Random Forest, calibrated; threshold chosen on the validation partition by F1 (precision is poor on this data, so recall is not over-weighted as it is for diabetes). Hospital department was tested: it lifts ROC-AUC only 0.826 → 0.842 and means nothing to a patient, so it is not used; hyperparameter tuning gave no gain.

| Test set (9,403 rows, 6.9% positive) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Threshold 0.5 | 0.925 | 0.362 | 0.111 | 0.170 | 0.827 | 0.246 | 0.059 |
| Tuned threshold 0.122 (used by the app) | 0.849 | 0.234 | 0.524 | 0.323 | 0.827 | 0.246 | 0.059 |

Fairness by age band (recall / FPR): 40-64 0.24 / 0.04; 65+ 0.61 / 0.32; <40 0.20 / 0.01.
Most important inputs (mean |SHAP|): age, past community UTIs, acute admission.

## Limitations
- Self-reported US survey data (BRFSS 2014), no glucose/HbA1c; the model estimates risk from lifestyle and history, not a diagnosis. Target includes prediabetes.
- Younger and normal-BMI people are detected less often (see fairness above).
- **UTI model:** predicts UTI *during a hospital admission* (Danish hospitals), not community UTI symptoms; precision is low (~0.23) at the tuned threshold, the test partition is small, and the model has only 9 coarse history inputs. If you have symptoms, see a clinician.
- The Dryad download is protected by bot-detection: download the zip in a browser and unzip into `data/uti/`.
