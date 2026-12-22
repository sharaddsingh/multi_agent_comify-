"""Marketing and analytics use stored records, never sample performance numbers."""
from fastapi.testclient import TestClient


def test_marketing_endpoint_has_no_sample_metrics():
    from app import api
    client = TestClient(api.app)
    data = client.get("/api/marketing").json()
    assert data["sample_data"] is False
    assert "unavailable" in data
    assert "open_rate" in data["unavailable"]
    assert client.get("/api/analytics").status_code == 200
