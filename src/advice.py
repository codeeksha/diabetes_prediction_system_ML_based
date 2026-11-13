"""Rule-based health assessment and generic diet/lifestyle suggestions. Not medical advice."""
DISCLAIMER = ("This tool is an educational decision-support aid, not a medical device or diagnosis. "
              "Consult a qualified clinician or registered dietitian before changing diet or treatment.")


def assess(row: dict) -> list:
    """Return (label, status, note) tuples; status in good/watch/high."""
    out = []
    bmi = row.get("BMI")
    if bmi:
        if bmi < 18.5: out.append(("BMI", "watch", f"{bmi:.1f}: underweight."))
        elif bmi < 25: out.append(("BMI", "good", f"{bmi:.1f}: healthy weight."))
        elif bmi < 30: out.append(("BMI", "watch", f"{bmi:.1f}: overweight."))
        else: out.append(("BMI", "high", f"{bmi:.1f}: obese range."))
    if row.get("HighBP"): out.append(("Blood pressure", "high", "You reported high blood pressure."))
    if row.get("HighChol"): out.append(("Cholesterol", "high", "You reported high cholesterol."))
    if not row.get("PhysActivity"): out.append(("Activity", "watch", "No physical activity in the past 30 days."))
    if row.get("Smoker"): out.append(("Smoking", "watch", "Smoking raises diabetes and heart risk."))
    if row.get("HvyAlcoholConsump"): out.append(("Alcohol", "watch", "Heavy alcohol use reported."))
    if not row.get("Fruits") or not row.get("Veggies"):
        out.append(("Diet", "watch", "Fruit and/or vegetables are not eaten daily."))
    if (row.get("GenHlth") or 0) >= 4: out.append(("General health", "high", "You rate your health as fair or poor."))
    if row.get("HeartDiseaseorAttack") or row.get("Stroke"):
        out.append(("Cardiovascular", "high", "History of heart disease/attack or stroke."))
    if not out or all(s == "good" for _, s, _ in out):
        out.append(("Overall", "good", "No major risk factors reported."))
    return out


def suggestions(row: dict, risk: float, threshold: float) -> dict:
    diet = ["Fill half your plate with non-starchy vegetables; choose whole grains over refined carbs.",
            "Prefer water or unsweetened drinks; avoid sugary beverages and juices.",
            "Include lean protein and healthy fats (legumes, fish, nuts, olive oil)."]
    lifestyle = ["Aim for 150 minutes/week of moderate activity (e.g. brisk walking).",
                 "Sleep 7-9 hours and manage stress."]
    if not row.get("Fruits") or not row.get("Veggies"):
        diet.append("Aim for fruit and vegetables every day.")
    if (row.get("BMI") or 0) >= 25:
        lifestyle.append("A 5-7% weight loss substantially lowers type 2 diabetes risk.")
    if row.get("Smoker"): lifestyle.append("Consider a smoking-cessation programme.")
    if row.get("HvyAlcoholConsump"): lifestyle.append("Reduce alcohol intake.")
    if risk >= threshold:
        lifestyle.append("Book a fasting glucose / HbA1c test with a clinician soon.")
    else:
        lifestyle.append("Repeat screening at least yearly, sooner if symptoms appear.")
    return {"diet": diet, "lifestyle": lifestyle, "disclaimer": DISCLAIMER}
