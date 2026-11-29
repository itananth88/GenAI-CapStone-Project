"""REST API, budget guard and the MCP tool server."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from resolveai.api import main as api
from resolveai.llm import BudgetExceeded, LLMRouter, start_budget

from .conftest import FakeLLM


@pytest.fixture
def client(service):
    api.set_service(service)
    with TestClient(api.app) as c:
        yield c
    api.set_service(None)


def test_health_ready_metrics(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"
    client.post("/v1/chat", json={"customer_id": "CUST-1002", "message": "Where is ORD-50005?"})
    text = client.get("/metrics").text
    assert "resolve_tickets_total" in text and "resolve_agent_runs_total" in text


def test_chat_flow_and_thread(client):
    r = client.post("/v1/chat", json={"customer_id": "CUST-1002", "message": "Where is ORD-50005?"}).json()
    hist = client.get(f"/v1/threads/{r['thread_id']}").json()
    assert hist["messages"][0]["role"] == "customer" and len(hist["messages"]) == 2
    assert client.get(f"/v1/threads/{r['thread_id']}/trace").json()["nodes"]


def test_approval_endpoints(client):
    r = client.post("/v1/chat", json={"customer_id": "CUST-1002", "message": "Laptop ORD-50004 damaged, refund"}).json()
    assert r["status"] == "awaiting_approval"
    pending = client.get("/v1/approvals").json()
    assert pending[0]["refund_id"] == r["approval"]["refund_id"]
    done = client.post(f"/v1/approvals/{pending[0]['refund_id']}", json={"approved": True, "reviewer": "asha"}).json()
    assert done["status"] == "resolved"
    assert client.post("/v1/approvals/RF-NOPE", json={"approved": True}).status_code == 404


def test_validation_and_ownership(client):
    assert client.post("/v1/chat", json={"customer_id": "bob", "message": "hi"}).status_code == 422
    assert client.post("/v1/chat", json={"customer_id": "CUST-9999", "message": "hi"}).status_code == 404
    r = client.post("/v1/chat", json={"customer_id": "CUST-1001", "message": "Where is ORD-50001?"}).json()
    hijack = client.post("/v1/chat", json={"customer_id": "CUST-1002", "message": "hi", "thread_id": r["thread_id"]})
    assert hijack.status_code == 403


def test_api_key(client, monkeypatch):
    from resolveai.config import get_settings

    monkeypatch.setattr(get_settings(), "api_key", "secret")
    assert client.get("/v1/approvals").status_code == 401
    assert client.get("/v1/approvals", headers={"X-API-Key": "secret"}).status_code == 200


def test_not_implemented_returns_501(client, service, monkeypatch):
    def todo(*a, **k):
        raise NotImplementedError("RES-104: implement triage")

    monkeypatch.setattr(service, "chat", todo)
    r = client.post("/v1/chat", json={"customer_id": "CUST-1001", "message": "hi"})
    assert r.status_code == 501 and r.json()["todo"] == "RES-104: implement triage"


def test_llm_budget_stops_runaway_agents():
    router = LLMRouter(FakeLLM(), FakeLLM(), max_calls_per_ticket=2)
    start_budget()
    router.record("small", "a")
    router.record("small", "b")
    with pytest.raises(BudgetExceeded):
        router.record("small", "c")


def test_mcp_server_exposes_scoped_tools(settings, store, retriever, monkeypatch, tmp_path):
    from langchain_mcp_adapters.client import MultiServerMCPClient

    root = Path(__file__).resolve().parents[1]
    env = {
        "RESOLVE_DB_PATH": str(settings.db_path),
        "RESOLVE_MODELS_DIR": str(settings.models_dir),
        "RESOLVE_CHROMA_DIR": str(tmp_path / "mcp-chroma"),
        "PYTHONPATH": str(root),
        "RESOLVE_OLLAMA_URL": "http://127.0.0.1:9",
    }  # no model server: policy search degrades, order tools work

    async def run():
        client = MultiServerMCPClient(
            {
                "zyrovo": {
                    "command": sys.executable,
                    "args": ["-m", "resolveai.mcp_server"],
                    "transport": "stdio",
                    "env": env,
                    "cwd": str(root),
                }
            }
        )
        tools = {t.name: t for t in await client.get_tools()}
        assert {"lookup_order", "list_customer_orders", "check_refund_eligibility", "search_policies"} <= set(tools)
        own = await tools["lookup_order"].ainvoke({"customer_id": "CUST-1002", "order_id": "ORD-50005"})
        other = await tools["lookup_order"].ainvoke({"customer_id": "CUST-1001", "order_id": "ORD-50004"})
        return own, other

    own, other = asyncio.run(run())
    as_text = lambda res: res if isinstance(res, str) else json.dumps(res)  # noqa: E731
    assert "Smartwatch" in as_text(own) and "order_not_found" in as_text(other)
