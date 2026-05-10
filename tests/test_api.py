"""End-to-end tests for the DP accountant service."""
from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch, tmp_path):
    db = tmp_path / "dp-ledger.sqlite3"
    monkeypatch.setenv("DP_LEDGER_PATH", str(db))
    monkeypatch.setenv("DP_USER_YEARLY_BUDGET", "10.0")
    import importlib

    from app import ledger as ledger_mod
    from app import main as main_mod

    importlib.reload(ledger_mod)
    importlib.reload(main_mod)
    yield TestClient(main_mod.app)


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["service"] == "dp-accountant"


def test_check_returns_full_budget_for_new_user(client):
    user = f"u-{uuid.uuid4().hex[:8]}"
    r = client.post("/v1/budget/check", json={"user_id": user, "epsilon_request": 1.0})
    assert r.status_code == 200
    body = r.json()
    assert body["epsilon_budget"] == 10.0
    assert body["epsilon_remaining"] == 10.0
    assert body["allowed"] is True


def test_spend_and_remaining_decreases(client):
    user = f"u-{uuid.uuid4().hex[:8]}"
    r = client.post(
        "/v1/budget/spend",
        json={
            "user_id": user,
            "delta": 1e-7,
            "purpose": "cohort_query",
            "mechanism": {
                "kind": "gaussian",
                "sensitivity": 1.0,
                "noise_multiplier": 5.0,
                "sample_rate": 0.01,
                "steps": 1,
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["epsilon_spent_now"] > 0
    assert body["epsilon_remaining"] < body["epsilon_budget"]
    assert len(body["receipt_id"]) == 32

    chk = client.post("/v1/budget/check", json={"user_id": user, "epsilon_request": 0.001}).json()
    assert chk["epsilon_spent"] == pytest.approx(body["epsilon_spent_now"], rel=1e-9)


def test_budget_exceeded_returns_409(client):
    user = f"u-{uuid.uuid4().hex[:8]}"
    # Spend with very low noise so epsilon is large
    r = client.post(
        "/v1/budget/spend",
        json={
            "user_id": user,
            "delta": 1e-7,
            "purpose": "stress",
            "mechanism": {
                "kind": "gaussian",
                "sensitivity": 1.0,
                "noise_multiplier": 0.1,
                "sample_rate": 1.0,
                "steps": 100,
            },
        },
    )
    assert r.status_code == 409
    assert r.json()["code"] == "budget_exceeded"


def test_ledger_lists_entries(client):
    user = f"u-{uuid.uuid4().hex[:8]}"
    for i in range(3):
        client.post(
            "/v1/budget/spend",
            json={
                "user_id": user,
                "delta": 1e-7,
                "purpose": f"q{i}",
                "mechanism": {
                    "kind": "laplace",
                    "sensitivity": 1.0,
                    "noise_multiplier": 100.0,
                    "sample_rate": 1.0,
                    "steps": 1,
                },
            },
        )
    entries = client.get(f"/v1/ledger/{user}").json()
    assert len(entries) == 3
    assert {e["purpose"] for e in entries} == {"q0", "q1", "q2"}


def test_laplace_epsilon_basic_composition(client):
    """1/b * steps with no subsampling."""
    user = f"u-{uuid.uuid4().hex[:8]}"
    r = client.post(
        "/v1/budget/spend",
        json={
            "user_id": user,
            "delta": 1e-7,
            "purpose": "lap",
            "mechanism": {
                "kind": "laplace",
                "sensitivity": 1.0,
                "noise_multiplier": 10.0,  # b = 10 -> eps_per_step = 0.1
                "sample_rate": 1.0,
                "steps": 5,
            },
        },
    )
    assert r.status_code == 200
    eps = r.json()["epsilon_spent_now"]
    # 0.1 * 5 = 0.5 (with possible floating tolerance)
    assert eps == pytest.approx(0.5, rel=1e-6)


def test_status_endpoint(client):
    user = f"u-{uuid.uuid4().hex[:8]}"
    r = client.get(f"/v1/budget/{user}")
    assert r.status_code == 200
    assert r.json()["epsilon_remaining"] == 10.0


def test_config_endpoint(client):
    r = client.get("/v1/config")
    assert r.status_code == 200
    assert r.json()["epsilon_budget_per_user"] == 10.0
