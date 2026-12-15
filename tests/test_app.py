"""App tests that replay real FDIC API responses (saved in the fix archive) instead of calling the network.
Run: python -m pytest -q tests/test_app.py"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "data" / "raw" / "fdic_raw_fix" / "api_fixtures"
sys.path.insert(0, str(ROOT / "app"))

if not FIX.exists():  # fresh clone: unpack the saved API responses from the fix archive
    import tarfile
    with tarfile.open(ROOT / "data" / "raw" / "fdic_raw_fix_20261214.tar.gz", "r:gz") as t:
        t.extractall(ROOT / "data" / "raw", members=[m for m in t.getmembers() if "/api_fixtures/" in m.name],
                     filter="data")


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    """Routes the app's API calls to saved real responses."""
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        if self.fail:
            raise ConnectionError("network down")
        f = params.get("filters", "")
        if url.endswith("/financials"):
            cert = f.split(":")[1]
            name = {"11063": "financials_11063.json", "7593": "financials_7593.json"}.get(cert)
            return FakeResponse(json.loads((FIX / name).read_text()) if name else {"data": []})
        if url.endswith("/institutions") and f.startswith("CERT:"):
            return FakeResponse(json.loads((FIX / "institution_11063.json").read_text()))
        return FakeResponse(json.loads((FIX / "search_citizens.json").read_text()))


@pytest.fixture(scope="module")
def app_module():
    import app as app_mod
    return app_mod


def test_search_live(app_module):
    app_module.client.s = FakeSession()
    r = app_module.app.test_client().get("/api/search?q=citizens")
    d = r.get_json()
    assert r.status_code == 200 and d["source"] == "live" and len(d["results"]) > 0
    assert "NAME:*citizens*" in app_module.client.s.calls[0][1]["filters"]


def test_bank_live_score(app_module):
    app_module.client.s = FakeSession()
    r = app_module.app.test_client().get("/api/bank/11063")
    d = r.get_json()
    assert r.status_code == 200 and d["source"] == "live"
    assert 0 <= d["probability"] <= 1 and d["band"] in {"Low", "Watch", "High", "Critical"}
    assert d["report_quarter"] == "2026Q3" and len(d["drivers"]) == 6 and len(d["history"]["quarters"]) == 6


def test_offline_fallback(app_module):
    app_module.client.s = FakeSession(fail=True)
    tc = app_module.app.test_client()
    d = tc.get("/api/search?q=citizens").get_json()
    assert d["source"] == "offline" and len(d["results"]) > 0
    b = tc.get("/api/bank/11063").get_json()
    assert b["source"] == "offline" and 0 <= b["probability"] <= 1


def test_model_endpoint(app_module):
    d = app_module.app.test_client().get("/api/model").get_json()
    assert "test_metrics_2015_2025" in d and "cases" in d


def test_index_page(app_module):
    r = app_module.app.test_client().get("/")
    assert r.status_code == 200 and b"BankSentinel" in r.data
