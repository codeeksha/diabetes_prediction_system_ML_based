"""Data loading and preprocessing for the CDC Diabetes Health Indicators dataset (UCI 891)."""
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cdc_diabetes.csv"
TARGET = "Diabetes_binary"  # 0 = no diabetes, 1 = prediabetes/diabetes
FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
    "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]
SEX_CODE = {"male": 1, "female": 0}
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH):
    import pandas as pd
    return pd.read_csv(path)


def split_data(df, test_size: float = 0.2):
    """Stratified train/test split; the test set is used once for final evaluation."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=test_size,
                            stratify=df[TARGET], random_state=RANDOM_STATE)


def age_to_code(age_years: float) -> int:
    """BRFSS 13-level age category: 1 = 18-24, 2 = 25-29, ... 12 = 75-79, 13 = 80+."""
    if age_years < 25:
        return 1
    return int(min(13, 2 + (age_years - 25) // 5))


def build_pipeline(model) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", model)])
