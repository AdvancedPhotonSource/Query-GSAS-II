"""Web-server defaults: local-only binding and a protected /ingest route."""
import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from gsas_query import app as app_module


@pytest.fixture
def client(monkeypatch):
    started = []
    monkeypatch.setattr(app_module.subprocess, "Popen", lambda *a, **k: started.append(a))
    c = TestClient(app_module.app)
    c.started = started
    return c


def test_ingest_is_disabled_without_admin_key(client, monkeypatch):
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    r = client.post("/ingest")
    assert r.status_code == 403 and "disabled" in r.json()["detail"]
    assert client.started == []


@pytest.mark.parametrize("header", [None, "wrong", ""])
def test_ingest_rejects_missing_or_wrong_key(client, monkeypatch, header):
    monkeypatch.setenv("ADMIN_KEY", "s3cret")
    headers = {} if header is None else {"X-Admin-Key": header}
    assert client.post("/ingest", headers=headers).status_code == 403
    assert client.started == []


def test_ingest_starts_with_the_right_key(client, monkeypatch):
    monkeypatch.setenv("ADMIN_KEY", "s3cret")
    r = client.post("/ingest", headers={"X-Admin-Key": "s3cret"})
    assert r.status_code == 200 and len(client.started) == 1


def test_server_binds_to_localhost_by_default(monkeypatch):
    import sys, types
    from gsas_query import _web
    seen = {}
    monkeypatch.setitem(sys.modules, "uvicorn",
                        types.SimpleNamespace(run=lambda app, host, port: seen.update(host=host, port=port)))
    monkeypatch.delenv("HOST", raising=False)
    _web.main()
    assert seen["host"] == "127.0.0.1"
    monkeypatch.setenv("HOST", "0.0.0.0")
    _web.main()
    assert seen["host"] == "0.0.0.0"


def test_version_string_matches_pyproject():
    import re
    from pathlib import Path
    import gsas_query
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert gsas_query.__version__ == re.search(r'^version = "([^"]+)"', text, re.M).group(1)
