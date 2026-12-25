import pytest
from fastapi.testclient import TestClient

GOOD = dict(district="Mirabad", area_m2=60, rooms=2, floor=4, floors_total=9,
            building_type="new", renovation="good")


@pytest.fixture()
def client(trained_model, monkeypatch):
    path, _ = trained_model
    monkeypatch.setenv("MODEL_PATH", str(path))
    import importlib
    import api.main as m
    importlib.reload(m)
    with TestClient(m.app) as c:
        yield c


def test_health_and_page(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert "Estimate price" in client.get("/").text


def test_predict_returns_sensible_range(client):
    j = client.post("/predict", json=GOOD).json()
    assert j["price_low_usd"] <= j["price_usd"] <= j["price_high_usd"]
    assert 20_000 < j["price_usd"] < 500_000


def test_bigger_apartment_costs_more(client):
    small = client.post("/predict", json={**GOOD, "area_m2": 40, "rooms": 1}).json()
    big = client.post("/predict", json={**GOOD, "area_m2": 110, "rooms": 3}).json()
    assert big["price_usd"] > small["price_usd"]


def test_central_district_costs_more_than_outskirts(client):
    a = client.post("/predict", json={**GOOD, "district": "Mirabad"}).json()
    b = client.post("/predict", json={**GOOD, "district": "Bektemir"}).json()
    assert a["price_usd"] > b["price_usd"]


@pytest.mark.parametrize("bad", [
    {"floor": 15}, {"district": "Atlantis"}, {"area_m2": 5}, {"rooms": 0}, {"building_type": "castle"}])
def test_invalid_input_rejected(client, bad):
    assert client.post("/predict", json={**GOOD, **bad}).status_code == 422


def test_no_model_gives_503(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    import importlib
    import api.main as m
    importlib.reload(m)
    with TestClient(m.app) as c:
        assert c.get("/health").json() == {"status": "no_model"}
        assert c.post("/predict", json=GOOD).status_code == 503
