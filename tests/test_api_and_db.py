"""Integration tests for FastAPI endpoints and SQLAlchemy persistence."""

from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from alphasense.database.models import AuditEventRecord


def test_health_and_system_info_endpoints(client: TestClient) -> None:
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["database_ok"] is True
    assert health_data["cache_ok"] is True

    info_resp = client.get("/api/v1/system/info")
    assert info_resp.status_code == 200
    info_data = info_resp.json()
    assert info_data["market_timezone"] == "Asia/Kolkata"
    assert "NSE" in info_data["supported_markets"]
    assert len(info_data["supported_horizons"]) == 6


def test_validate_constraints_endpoint(client: TestClient) -> None:
    payload = {
        "capital_inr": 150000,
        "loss_limit_type": "inr",
        "max_loss_value": 7500,
        "horizon": "6_months",
        "risk_preference": "moderate",
        "preferred_market": "NSE",
        "market_cap_preference": "large_cap",
        "sector_preferences": ["Banking", "IT"],
    }
    resp = client.post("/api/v1/constraints/validate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is True
    assert body["constraints"]["max_loss_inr"] == 7500.0
    assert body["constraints"]["max_loss_pct"] == 5.0
    assert len(body["implications"]) >= 4


def test_validate_constraints_rejects_excessive_loss(client: TestClient) -> None:
    payload = {
        "capital_inr": 10000,
        "loss_limit_type": "inr",
        "max_loss_value": 12000,
    }
    resp = client.post("/api/v1/constraints/validate", json=payload)
    assert resp.status_code == 422


def test_save_and_list_constraint_profiles(
    client: TestClient,
    test_engine: Engine,
) -> None:
    create_payload = {
        "name": "Conservative Monthly Plan",
        "constraints": {
            "capital_inr": 500000,
            "loss_limit_type": "percentage",
            "max_loss_value": 3.0,
            "horizon": "1_month",
            "risk_preference": "conservative",
            "preferred_market": "BOTH",
            "market_cap_preference": "large_cap",
            "sector_preferences": ["FMCG", "Pharma"],
        },
    }
    post_resp = client.post("/api/v1/constraints/profiles", json=create_payload)
    assert post_resp.status_code == 201
    created = post_resp.json()
    assert created["name"] == "Conservative Monthly Plan"
    assert created["max_loss_inr"] == 15000.0
    assert created["sector_preferences"] == ["FMCG", "Pharma"]

    list_resp = client.get("/api/v1/constraints/profiles")
    assert list_resp.status_code == 200
    profiles = list_resp.json()
    assert len(profiles) == 1
    assert profiles[0]["id"] == created["id"]

    with Session(test_engine) as session:
        events = session.scalars(select(AuditEventRecord)).all()
        assert len(events) == 1
        assert events[0].event_type == "constraint_profile_saved"
