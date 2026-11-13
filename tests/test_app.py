import re

import pytest

from app.app import FIELDS, UTI_FIELDS, app
from src.preprocess import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "models" / "model.joblib").exists(), reason="run src.train first")


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def form_data(**over):
    d = {n: str(default) for n, _, _, _, default, _ in FIELDS}
    d.update({k: str(v) for k, v in over.items()})
    return d


def test_welcome_and_gender_pages(client):
    assert b"Get started" in client.get("/").data
    assert b"Choose your gender" in client.get("/gender").data


def test_gender_gating(client):
    for url in ("/male/form", "/female/assessment", "/female/results", "/male/result"):
        r = client.get(url)
        assert r.status_code == 302 and r.headers["Location"].endswith("/gender")
    client.post("/gender", data={"gender": "male"})
    assert client.get("/female/assessment").status_code == 302  # male cannot see female pages
    assert client.post("/gender", data={"gender": "x"}).status_code == 400


def test_male_flow_has_no_pregnancy_and_no_uti(client):
    r = client.post("/gender", data={"gender": "male"}, follow_redirects=True)
    assert b"Diabetes Risk Assessment" in r.data and b"UTI" not in r.data
    form = client.get("/male/form").data
    assert b"regnan" not in form
    res = client.post("/male/form", data=form_data(), follow_redirects=True)
    assert res.status_code == 200 and b"Diabetes Risk Prediction" in res.data and b"data:image/png;base64" in res.data
    assert re.search(rb"\d+%", res.data)


def test_female_flow(client):
    r = client.post("/gender", data={"gender": "female"}, follow_redirects=True)
    assert b"Female Health Assessment" in r.data and b"UTI Risk Assessment" in r.data
    res = client.post("/female/diabetes/form", data=form_data(Age=55, BMI=34, HighBP=1), follow_redirects=True)
    assert b"Diabetes Risk Prediction" in res.data
    final = client.get("/female/results")
    assert b"Female Results Page" in final.data and b"Not completed yet" in final.data
    assert b"UTI Risk Assessment" in client.get("/female/uti").data


def uti_data(**over):
    d = {n: str(default) for n, _, _, _, default, _ in UTI_FIELDS}
    d.update({k: str(v) for k, v in over.items()})
    return d


def test_female_uti_flow(client):
    client.post("/gender", data={"gender": "female"})
    r = client.post("/female/uti/form", data=uti_data(age=70, previous_CAI_UTI=3, Previous_IUC=2), follow_redirects=True)
    assert b"UTI Risk Prediction" in r.data and b"data:image/png;base64" in r.data
    assert b"UTI (during a hospital stay)" in client.get("/female/results").data
    bad = client.post("/female/uti/form", data=uti_data(age=5))
    assert b"must be between" in bad.data


def test_male_cannot_reach_uti(client):
    client.post("/gender", data={"gender": "male"})
    for url in ("/female/uti", "/female/uti/form", "/female/uti/result"):
        r = client.get(url)
        assert r.status_code == 302 and r.headers["Location"].endswith("/gender")


def test_uti_history_raises_risk(client):
    from app.app import predict_uti
    base = {n: float(d) for n, _, _, _, d, _ in UTI_FIELDS}
    worse = dict(base, previous_CAI_UTI=4, Previous_IUC=3, age=75)
    assert predict_uti(worse)["risk"] > predict_uti(base)["risk"]


def test_validation_rejects_bad_input(client):
    client.post("/gender", data={"gender": "male"})
    r = client.post("/male/form", data=form_data(BMI=500))
    assert r.status_code == 200 and b"must be between" in r.data
    r = client.post("/male/form", data=form_data(Age="abc"))
    assert b"enter a number" in r.data


def test_sex_changes_model_input(client):
    from app.app import predict
    vals = {n: float(d) for n, _, _, _, d, _ in FIELDS}
    assert predict("male", vals)["risk"] != predict("female", vals)["risk"]


def test_about_model(client):
    assert b"About the model" in client.get("/about-model").data
