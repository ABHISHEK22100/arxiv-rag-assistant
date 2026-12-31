from fastapi.testclient import TestClient

from arxiv_rag.serving import api as api_module


def test_health():
    client = TestClient(api_module.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_retrieve_only(sample_index, monkeypatch):
    monkeypatch.setenv("ARXIV_RAG_CONFIG", "configs/test.yaml")
    api_module.get_pipeline.cache_clear()
    client = TestClient(api_module.app)
    response = client.post(
        "/query",
        json={"question": "How does LoRA reduce trainable parameters?", "retrieve_only": True},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["hits"]
    assert payload["hits"][0]["arxiv_id"] == "sample.lora01"
    api_module.get_pipeline.cache_clear()


def test_query_mock_generation(sample_index, monkeypatch):
    monkeypatch.setenv("ARXIV_RAG_CONFIG", "configs/test.yaml")
    api_module.get_pipeline.cache_clear()
    client = TestClient(api_module.app)
    response = client.post(
        "/query",
        json={"question": "How does LoRA reduce trainable parameters?"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert "text" in payload
    assert payload["contexts"]
    api_module.get_pipeline.cache_clear()
