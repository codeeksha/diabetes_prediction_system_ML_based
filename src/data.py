"""Fetch datasets. Run: python -m src.data"""
import os
import sys

import certifi

from .preprocess import DATA_PATH, ROOT

UTI_DIR = ROOT / "data" / "uti"
UTI_URLS = {
    "UTIEntryModel2017to2018Dataset.xlsx": "https://datadryad.org/downloads/file_stream/612341",
    "UTIEntryModel2017to2018readme.txt": "https://datadryad.org/downloads/file_stream/612342",
}


def fetch_cdc() -> None:
    """CDC Diabetes Health Indicators (UCI id=891) -> data/cdc_diabetes.csv"""
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # python.org builds lack a CA bundle on macOS
    from ucimlrepo import fetch_ucirepo
    d = fetch_ucirepo(id=891)
    df = d.data.features.copy()
    df["Diabetes_binary"] = d.data.targets["Diabetes_binary"]
    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"CDC: {df.shape} -> {DATA_PATH}")


def check_uti() -> None:
    missing = [n for n in UTI_URLS if not (UTI_DIR / n).exists()]
    if missing:
        print("UTI (Dryad doi:10.5061/dryad.6djh9w107): automated download is blocked (HTTP 403).\n"
              f"Download manually in a browser and place in {UTI_DIR}/ : {', '.join(missing)}")
    else:
        print("UTI files present.")


if __name__ == "__main__":
    fetch_cdc()
    check_uti()
    sys.exit(0)
