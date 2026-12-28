import numpy as np
import pytest

from churnops import data, modeling, monitor
from churnops.api import app, validate

GOOD = {"age": 40, "tenure_months": 5, "monthly_charges": 85.0, "support_calls_6m": 3,
        "late_payments_12m": 1, "num_services": 2, "contract": "month-to-month",
        "internet_service": "fiber", "payment_method": "electronic-check",
        "paperless_billing": "yes", "has_partner": "no"}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    df = data.generate(3000, seed=1)
    model, metrics, run, _ = modeling.train(df, seed=1, registry=str(d / "runs"))
    path = str(d / "model.joblib")
    modeling.save(model, metrics, df, path)
    return path, metrics


def test_generation_is_reproducible_and_messy():
    a, b = data.generate(500, seed=3), data.generate(500, seed=3)
    assert a.equals(b)
    assert a.isna().any().any()
    assert 0.1 < a[data.TARGET].mean() < 0.5


def test_split_has_no_overlap():
    df = data.generate(1000, seed=2).reset_index(drop=True)
    tr, va, te = modeling.split(df, seed=2)
    assert not (set(tr.index) & set(va.index)) and not (set(tr.index) & set(te.index))
    assert not (set(va.index) & set(te.index))
    assert len(tr) + len(va) + len(te) == len(df)


def test_threshold_matches_cost_ratio():
    rng = np.random.default_rng(0)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(int)           # perfectly calibrated scores
    thr, _ = modeling.best_threshold(y, p)
    expected = modeling.COST_FP / (modeling.COST_FP + modeling.COST_FN)
    assert abs(thr - expected) < 0.05


def test_psi_detects_shift_but_not_noise():
    ref = data.generate(5000, seed=0)
    same = data.generate(5000, seed=5)
    shifted = data.generate(5000, seed=5, drift=1.0)
    assert monitor.drift_report(ref, same).psi.max() < 0.1
    rep = monitor.drift_report(ref, shifted)
    assert rep.iloc[0].status == "SIGNIFICANT"


def test_model_beats_naive_strategies(trained):
    _, m = trained
    assert m["test_auc"] > 0.7
    assert m["test_cost_at_threshold"] < min(m["test_cost_flag_nobody"], m["test_cost_flag_everybody"])


def test_validate_rejects_bad_records():
    with pytest.raises(ValueError):
        validate({**GOOD, "contract": "lifetime"})
    with pytest.raises(ValueError):
        validate({**GOOD, "age": -3})
    with pytest.raises(ValueError):
        validate({k: v for k, v in GOOD.items() if k != "age"})


def test_api(trained, monkeypatch):
    import churnops.api as api
    monkeypatch.setenv("MODEL_PATH", trained[0])
    api._bundle = None
    c = app.test_client()
    assert c.get("/health").get_json() == {"status": "ok"}
    r = c.post("/predict", json=GOOD).get_json()
    assert 0 <= r["churn_probability"] <= 1 and isinstance(r["flag_for_retention"], bool)
    assert c.post("/predict", json={**GOOD, "age": "x"}).status_code == 400
    assert c.post("/predict", data="junk").status_code == 400
    b = c.post("/predict-batch", json={"customers": [GOOD, GOOD]}).get_json()
    assert len(b["predictions"]) == 2
    assert c.post("/predict-batch", json={"customers": []}).status_code == 400
    assert "threshold" in c.get("/model-info").get_json()
    api._bundle = None
