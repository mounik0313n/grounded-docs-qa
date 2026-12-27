import json

from tests.conftest import FAQ, HANDBOOK, make_pdf


def _upload(client, name, data):
    return client.post(
        "/api/documents", files=[("files", (name, data, "application/octet-stream"))]
    )


def test_health_and_ui(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["provider"] == "extractive"
    page = client.get("/")
    assert page.status_code == 200 and "grounded-docs-qa" in page.text


def test_upload_ask_and_cite(client):
    r = _upload(client, "handbook.md", HANDBOOK)
    assert r.status_code == 201
    assert r.json()["ingested"][0]["chunks"] >= 2
    _upload(client, "faq.md", FAQ)

    r = client.post("/api/ask", json={"question": "How many vacation days do employees get?"})
    body = r.json()
    assert r.status_code == 200
    assert body["found"] is True
    assert "24 days" in body["answer"]
    assert body["citations"][0]["source"] == "handbook.md"
    assert body["citations"][0]["section"] == "Vacation"
    meta = body["meta"]
    assert meta["provider"] == "extractive"
    assert {"retrieval", "generation", "total"} == set(meta["latency_ms"])


def test_pdf_upload_cites_page(client):
    pdf = make_pdf(
        ["Welcome to the onboarding guide.", "Badges are collected at reception desk B."]
    )
    assert _upload(client, "guide.pdf", pdf).status_code == 201
    body = client.post("/api/ask", json={"question": "Where are badges collected?"}).json()
    assert body["found"] and body["citations"][0]["page"] == 2


def test_not_found_answer(client):
    _upload(client, "handbook.md", HANDBOOK)
    body = client.post("/api/ask", json={"question": "Who won the 1998 world cup?"}).json()
    assert body["found"] is False
    assert body["answer"] == "Not found in the documents."
    assert body["citations"] == []


def test_upload_size_cap(client, settings):
    too_big = b"a " * (settings.max_upload_bytes // 2 + 10)
    r = _upload(client, "big.txt", too_big)
    assert r.status_code == 413


def test_unsupported_type_rejected(client):
    r = _upload(client, "script.exe", b"MZ")
    assert r.status_code == 415


def test_list_and_delete_documents(client):
    _upload(client, "faq.md", FAQ)
    docs = client.get("/api/documents").json()["documents"]
    assert [d["source"] for d in docs] == ["faq.md"]
    assert client.delete(f"/api/documents/{docs[0]['doc_id']}").status_code == 200
    assert client.get("/api/documents").json()["documents"] == []
    assert client.delete("/api/documents/nope").status_code == 404


def test_invalid_questions(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422
    assert client.post("/api/ask", json={"question": "x", "top_k": 99}).status_code == 422


def test_request_log_written_without_question_text(client, settings):
    _upload(client, "handbook.md", HANDBOOK)
    client.post("/api/ask", json={"question": "How many vacation days?"})
    lines = (settings.log_dir / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    for key in (
        "request_id",
        "provider",
        "model",
        "latency_ms",
        "tokens",
        "est_cost_usd",
        "found",
        "guardrail",
        "n_citations",
        "question_sha",
    ):
        assert key in record
    assert "question" not in record
