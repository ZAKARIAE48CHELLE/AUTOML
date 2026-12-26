"""A refused declaration names the field to correct."""
from fastapi.testclient import TestClient

try:
    from test_admin import COMPONENT, admin  # noqa: F401  (fixture)
except ImportError:
    from tests.test_admin import COMPONENT, admin  # noqa: F401


def test_the_message_names_the_field(admin):
    with TestClient(admin().app) as c:
        def why(kind, body):
            r = c.post(f"/admin/{kind}", json=body)
            assert r.status_code == 422
            return r.json()["message"]
        metric = {"id": "ma_metrique", "label": "Ma métrique", "task": ["classification"], "direction": "maximize"}
        assert why("metrics", {**metric, "id": "Mauvais Id"}).startswith("Déclaration invalide : id : minuscules, chiffres et _")
        assert why("metrics", {**metric, "id": "", "label": ""}).count(" : ") == 3   # both fields in one message
        assert why("metrics", {**metric, "label": ""}) == "Déclaration invalide : label : à remplir."
        assert "nope" in why("metrics", {**metric, "task": ["nope"]})
        assert "run(inputs, params)" in why("components", {**COMPONENT, "code": "x = 1"})
