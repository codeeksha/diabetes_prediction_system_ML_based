"""Rule-based UTI risk context and general prevention tips. Not medical advice."""
from .advice import DISCLAIMER


def uti_assess(row: dict) -> list:
    out = []
    if (row.get("previous_HAI_UTI") or 0) + (row.get("previous_CAI_UTI") or 0) > 0:
        out.append(("Past UTIs", "high", "Previous UTIs are the strongest history signal for another UTI."))
    if (row.get("Previous_IUC") or 0) > 0:
        out.append(("Catheter history", "watch", "Indwelling urinary catheters raise infection risk."))
    if row.get("ICD10_urinary_retention"): out.append(("Urinary retention", "high", "Incomplete bladder emptying raises UTI risk."))
    if row.get("ICD10_neurological_disease"): out.append(("Neurological disease", "watch", "Can affect bladder emptying."))
    if row.get("ICD10_COPD"): out.append(("COPD", "watch", "Chronic illness is associated with more hospital infections."))
    if (row.get("age") or 0) >= 65: out.append(("Age", "watch", "Risk rises with age."))
    if not out:
        out.append(("Overall", "good", "No major UTI risk factors reported."))
    return out


def uti_suggestions(row: dict, risk: float, threshold: float) -> dict:
    tips = ["Drink enough fluids and do not hold urine for long periods.",
            "Wipe front to back and keep the genital area clean and dry.",
            "Urinate after sexual intercourse."]
    if (row.get("Previous_IUC") or 0) > 0:
        tips.append("If a catheter is needed in hospital, ask each day whether it can be removed.")
    follow = ["Seek medical care promptly for burning when urinating, frequent urgent urination, "
              "cloudy or bloody urine, lower-abdominal pain, fever or back/flank pain."]
    if risk >= threshold:
        follow.insert(0, "Tell your care team about your UTI history if you are admitted, so they can watch for infection.")
    return {"diet": tips, "lifestyle": follow, "disclaimer": DISCLAIMER}
