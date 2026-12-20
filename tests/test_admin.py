"""Admin service (declarations shared by E1–E4), sandbox runner, and their use by E4."""
import importlib.util
import io
import uuid
import zipfile
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient

from test_e4_studio import approve_all, create, e4, edge, full_spec, node, wait_done, with_mocks  # noqa: F401 (e4 fixture)
from test_microservices import assert_api_error, load_service

ROOT = Path(__file__).resolve().parent.parent
TOKEN = "test-sandbox-token"
COMPONENT_CODE = "def run(inputs, params):\n    print('hello')\n    return {'out': {'split': inputs['split'][0], 'k': params.get('k', 1)}}\n"


@pytest.fixture
def admin(tmp_path, monkeypatch):
    def _load(secret: str = Fernet.generate_key().decode(), service_token: str = "svc-token"):
        monkeypatch.setenv("ADMIN_SECRET_KEY", secret)
        monkeypatch.setenv("ADMIN_SERVICE_TOKEN", service_token)
        monkeypatch.delenv("SANDBOX_URL", raising=False)
        return load_service("admin-service", tmp_path / f"admin_{uuid.uuid4().hex[:6]}.db", monkeypatch)
    return _load


@pytest.fixture
def sandbox(monkeypatch):
    monkeypatch.setenv("SANDBOX_TOKEN", TOKEN)
    spec = importlib.util.spec_from_file_location(f"sandbox_{uuid.uuid4().hex}", ROOT / "services" / "sandbox-runner" / "app" / "main.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COMPONENT = {"id": "echo_split", "label": "Echo split", "input_ports": [{"name": "split", "type": "Split"}],
             "output_ports": [{"name": "out", "type": "Split"}], "params": [{"name": "k", "type": "integer", "default": 1, "minimum": 0}],
             "code": COMPONENT_CODE}


# ---------------------------------------------------------------------------
def test_declarations_crud_and_validation(admin):
    m = admin()
    with TestClient(m.app) as c:
        t = {"id": "chi2", "name": "Test du χ²", "formula": r"\chi^2 = \sum_i \frac{(O_i - E_i)^2}{E_i}", "category": "indépendance"}
        assert c.post("/admin/tests", json=t).status_code == 201
        assert_api_error(c.post("/admin/tests", json=t), 409, "ALREADY_EXISTS")
        assert_api_error(c.post("/admin/tests", json={**t, "id": "Bad Id"}), 422, "VALIDATION_ERROR")
        assert c.put("/admin/tests/chi2", json={**t, "name": "χ² de Pearson"}).json()["name"] == "χ² de Pearson"

        model = {"id": "my_gbm", "label": "Mon GBM", "task": ["classification"], "dependencies": ["lightgbm>=4.0"],
                 "hyperparameters": [{"name": "n_estimators", "type": "integer", "default": 100, "minimum": 10, "maximum": 1000}]}
        assert c.post("/admin/models", json=model).status_code == 201
        assert_api_error(c.post("/admin/models", json={**model, "id": "random_forest"}), 409, "BUILTIN_ID")
        assert_api_error(c.post("/admin/models", json={**model, "id": "x2", "task": ["nope"]}), 422)
        assert_api_error(c.post("/admin/models", json={**model, "id": "x3", "dependencies": ["rm -rf /"]}), 422)
        bad_hp = {**model, "id": "x4", "hyperparameters": [{"name": "a", "type": "integer", "minimum": 5, "maximum": 1}]}
        assert_api_error(c.post("/admin/models", json=bad_hp), 422)
        assert c.post("/admin/metrics", json={"id": "my_score", "label": "Mon score", "task": ["classification"], "direction": "maximize"}).status_code == 201

        assert c.post("/admin/components", json=COMPONENT).status_code == 201
        assert_api_error(c.post("/admin/components", json={**COMPONENT, "id": "c2", "code": "x = 1"}), 422)
        assert_api_error(c.post("/admin/components", json={**COMPONENT, "id": "c3", "code": "def run(:"}), 422)
        assert_api_error(c.post("/admin/components", json={**COMPONENT, "id": "c4", "output_ports": [{"name": "o", "type": "Nope"}]}), 422)

        cat = c.get("/admin/catalog").json()
        assert cat["tests"][0]["id"] == "chi2"
        spec = cat["models"][0]
        assert spec["params_schema"]["properties"]["n_estimators"] == {"type": "integer", "title": "n_estimators", "default": 100, "minimum": 10, "maximum": 1000}
        comp = cat["components"][0]
        assert comp["type"] == "custom.echo_split" and comp["operation_class"] == "L2" and comp["code"] == COMPONENT_CODE
        assert c.delete("/admin/tests/chi2").status_code == 204
        assert_api_error(c.get("/admin/tests/chi2"), 404)
        assert_api_error(c.get("/admin/unknown"), 404, "UNKNOWN_KIND")


def test_llm_api_key_is_encrypted_and_never_returned(admin):
    m = admin()
    with TestClient(m.app) as c:
        p = {"id": "openai", "name": "OpenAI", "kind": "openai", "model": "gpt-x", "api_key": "sk-secret-abcd"}
        r = c.post("/admin/llm-providers", json=p)
        assert r.status_code == 201 and r.json()["has_api_key"] and r.json()["api_key_hint"] == "••••abcd"
        for body in (c.get("/admin/llm-providers").text, c.get("/admin/catalog").text, c.get("/admin/llm-providers/openai").text):
            assert "sk-secret" not in body and "api_key_enc" not in body
        from app import store  # stored encrypted
        assert "sk-secret" not in str(store.get_doc("llm-providers", "openai"))

        assert_api_error(c.get("/admin/llm-providers/openai/secret"), 401)
        ok = c.get("/admin/llm-providers/openai/secret", headers={"Authorization": "Bearer svc-token"})
        assert ok.json()["api_key"] == "sk-secret-abcd"

        assert c.put("/admin/llm-providers/openai", json={**p, "api_key": None}).json()["has_api_key"]  # kept
        assert not c.put("/admin/llm-providers/openai", json={**p, "api_key": ""}).json()["has_api_key"]  # removed
        assert_api_error(c.post("/admin/llm-providers", json={"id": "local", "name": "Ollama", "kind": "ollama", "model": "llama3"}), 422)
        assert c.post("/admin/llm-providers", json={"id": "local", "name": "Ollama", "kind": "ollama", "model": "llama3",
                                                    "base_url": "http://ollama:11434"}).status_code == 201


def test_api_key_refused_without_secret_key(admin):
    m = admin(secret="")
    with TestClient(m.app) as c:
        r = c.post("/admin/llm-providers", json={"id": "openai", "name": "OpenAI", "kind": "openai", "model": "m", "api_key": "sk-1"})
        assert_api_error(r, 503, "SECRET_KEY_MISSING")


def test_sandbox_runs_isolated_and_reports_failures(sandbox):
    c = TestClient(sandbox.app)
    auth = {"Authorization": f"Bearer {TOKEN}"}
    assert c.post("/run", json={"code": COMPONENT_CODE}).status_code == 401
    ok = c.post("/run", headers=auth, json={"code": COMPONENT_CODE, "inputs": {"split": ["sp_1"]}, "params": {"k": 3}}).json()
    assert ok["status"] == "succeeded" and ok["outputs"] == {"out": {"split": "sp_1", "k": 3}} and "hello" in ok["stdout"]
    boom = c.post("/run", headers=auth, json={"code": "def run(i, p):\n    raise ValueError('nope')\n"}).json()
    assert boom["status"] == "failed" and "ValueError: nope" in boom["error"]
    bad = c.post("/run", headers=auth, json={"code": "def run(i, p):\n    return 3\n"}).json()
    assert bad["status"] == "failed" and "dict" in bad["error"]
    slow = c.post("/run", headers=auth, json={"code": "import time\ndef run(i, p):\n    time.sleep(30)\n", "timeout_s": 1}).json()
    assert slow["status"] == "timeout"
    env = c.post("/run", headers=auth, json={"code": "import os\ndef run(i, p):\n    return {'env': sorted(os.environ)}\n"}).json()
    assert "SANDBOX_TOKEN" not in env["outputs"]["env"]  # the runner's secrets are not visible to the code
    noisy = c.post("/run", headers=auth, json={"code": "def run(i, p):\n    print('x' * 500_000)\n    return {'out': 'ok'}\n"}).json()
    assert noisy["status"] == "succeeded" and len(noisy["stdout"]) <= sandbox.MAX_OUTPUT  # only the tail is kept


def test_e4_uses_admin_components_and_metrics(admin, sandbox, e4, monkeypatch):
    a = admin()
    ac = TestClient(a.app)
    ac.__enter__()
    try:
        assert ac.post("/admin/components", json=COMPONENT).status_code == 201
        assert ac.post("/admin/metrics", json={"id": "my_score", "label": "Mon score", "task": ["classification"], "direction": "maximize"}).status_code == 201

        monkeypatch.setenv("SANDBOX_TOKEN", TOKEN)
        m = e4()
        with_mocks(m)
        m.admin_catalog._client = ac
        m.adapters._clients["SANDBOX"] = TestClient(sandbox.app)
        with TestClient(m.app) as c:
            types = {n["type"] for n in c.get("/catalog/node-types").json()["node_types"]}
            assert "custom.echo_split" in types

            spec = full_spec(metrics=["my_score", "my_score"])
            spec["nodes"].append(node("cu", "custom.echo_split", k=7))
            spec["edges"].append(edge("e_cu", "sp", "split", "cu", "split"))
            wf, vid = create(c, spec)
            rep = c.get(f"/workflows/{wf}/versions/{vid}/validation").json()
            errors = [i for layer in rep["layers"] for i in layer["issues"] if i["severity"] == "error"]
            assert not errors, errors  # custom node type + admin metric accepted

            r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approve_all(c, m, vid)})
            assert r.status_code == 202, r.text
            e = wait_done(c, r.json()["execution_id"])
            runs = {x["node_id"]: x for x in e["node_runs"]}
            assert e["status"] == "succeeded", runs
            assert runs["cu"]["status"] == "succeeded"

            x = c.post("/exports", json={"execution_id": e["id"]})
            assert x.status_code in (200, 201, 202), x.text
            man = c.get(f"/exports/{x.json()['export_id']}").json()
            z = zipfile.ZipFile(io.BytesIO(c.get(man["bundle_uri"]).content))
            script = next(n for n in z.namelist() if n.endswith("_cu.py"))
            text = z.read(script).decode()
            assert text.startswith(COMPONENT_CODE.rstrip("\n")) and 'if __name__ == "__main__":' in text
    finally:
        ac.__exit__(None, None, None)


def test_catalog_readers_never_see_a_half_synced_catalog(e4, monkeypatch):
    """sync removes then re-adds custom.* entries; readers hold admin_catalog.lock so they never see one missing."""
    import threading
    import time

    m = e4()
    custom = dict(next(iter(m.CATALOG.values())), type="custom.race")
    versions = [{"components": [dict(custom, label=f"v{i}")], "metrics": []} for i in range(2)]
    calls = iter(range(10**9))
    monkeypatch.setattr(m.admin_catalog, "_fetch", lambda: versions[next(calls) % 2])  # catalog changes every sync
    m.admin_catalog.sync(m.CATALOG, force=True)
    stop, seen_missing, errors = threading.Event(), [], []

    def writer():
        while not stop.is_set():
            m.admin_catalog.sync(m.CATALOG, force=True)

    def reader():
        try:
            while not stop.is_set():
                types = {n.type for n in m.get_node_types()["node_types"]}
                if "custom.race" not in types:
                    seen_missing.append(1)
        except Exception as e:  # e.g. "dictionary changed size during iteration"
            errors.append(e)

    threads = [threading.Thread(target=writer)] + [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    time.sleep(1.0)
    stop.set()
    for t in threads:
        t.join()
    assert not errors and not seen_missing


def test_editing_a_component_does_not_change_an_existing_version(admin, sandbox, e4, monkeypatch):
    """T22: the component code is frozen in the version, for execution and for export."""
    a = admin()
    ac = TestClient(a.app)
    ac.__enter__()
    try:
        assert ac.post("/admin/components", json=COMPONENT).status_code == 201
        monkeypatch.setenv("SANDBOX_TOKEN", TOKEN)
        m = e4()
        with_mocks(m)
        m.admin_catalog._client = ac
        m.adapters._clients["SANDBOX"] = TestClient(sandbox.app)
        with TestClient(m.app) as c:
            spec = full_spec()
            spec["nodes"].append(node("cu", "custom.echo_split", k=7))
            spec["edges"].append(edge("e_cu", "sp", "split", "cu", "split"))
            wf, vid = create(c, spec)

            new_code = "def run(inputs, params):\n    raise RuntimeError('edited after the version was created')\n"
            assert ac.put("/admin/components/echo_split", json={**COMPONENT, "code": new_code}).status_code == 200
            m.admin_catalog.sync(m.CATALOG, force=True)  # E4 now sees the edited component

            r = c.post("/executions", json={"workflow_version_id": vid, "approval_ids": approve_all(c, m, vid)})
            e = wait_done(c, r.json()["execution_id"])
            assert e["status"] == "succeeded", {x["node_id"]: x["status"] for x in e["node_runs"]}  # old code ran
            x = c.post("/exports", json={"execution_id": e["id"]})
            man = c.get(f"/exports/{x.json()['export_id']}").json()
            z = zipfile.ZipFile(io.BytesIO(c.get(man["bundle_uri"]).content))
            text = z.read(next(n for n in z.namelist() if n.endswith("_cu.py"))).decode()
            assert text.startswith(COMPONENT_CODE.rstrip("\n")) and "edited after" not in text
    finally:
        ac.__exit__(None, None, None)
