"""Analytics uses stored records, never sample performance numbers."""
from fastapi.testclient import TestClient


def test_analytics_endpoint_has_no_sample_metrics():
    from app import api
    client = TestClient(api.app)
    data = client.get("/api/analytics").json()
    assert data["source"] == "stored_records"
    assert "unavailable" not in data
    assert "inbox_messages" not in data
    assert "campaigns" not in data
    assert client.get("/api/marketing").status_code == 404
    assert client.get("/api/campaigns").status_code == 404
    assert client.get("/api/inbox").status_code == 404
    assert client.get("/api/playground/scenarios").status_code == 404
    assert client.get("/api/integrations").status_code == 404
