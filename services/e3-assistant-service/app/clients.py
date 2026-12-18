"""Typed HTTP access to E1, E2, E4 and the admin service — public endpoints only (spec §6: never internal routes).

E3 never touches another service's database: everything goes through these documented APIs.
Each owner has its own httpx.Client so tests can inject an in-process app or a MockTransport.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from .config import ServiceUrls


class ServiceError(Exception):
    """A teammate service is unreachable or refused the request. Never hidden behind fake data."""

    def __init__(self, owner: str, status: int, code: str, message: str, details: Any = None):
        super().__init__(f"{owner} {status} {code}: {message}")
        self.owner, self.status, self.code, self.message, self.details = owner, status, code, message, details

    def as_dict(self) -> Dict[str, Any]:
        return {"owner": self.owner, "status": self.status, "code": self.code, "message": self.message,
                "details": self.details}


class ServiceClients:
    def __init__(self, urls: Optional[ServiceUrls] = None, **clients: httpx.Client):
        self.urls = urls or ServiceUrls()
        self._clients: Dict[str, httpx.Client] = dict(clients)

    def client(self, owner: str) -> httpx.Client:
        if owner not in self._clients:
            base = getattr(self.urls, owner.lower())
            if not base:
                raise ServiceError(owner, 503, "SERVICE_NOT_CONFIGURED", f"{owner}_SERVICE_URL n'est pas configuré.")
            self._clients[owner] = httpx.Client(base_url=base, timeout=self.urls.timeout_s)
        return self._clients[owner]

    def call(self, owner: str, method: str, path: str, *, params: Optional[Dict[str, Any]] = None,
             json: Any = None, headers: Optional[Dict[str, str]] = None) -> Any:
        try:
            r = self.client(owner).request(method, path, params=params, json=json, headers=headers)
        except httpx.HTTPError as e:
            raise ServiceError(owner, 503, "SERVICE_UNREACHABLE", f"{owner} injoignable : {e.__class__.__name__}") from e
        if r.status_code >= 400:
            try:
                body = r.json()
            except ValueError:
                body = {}
            body = body if isinstance(body, dict) else {}
            raise ServiceError(owner, r.status_code, str(body.get("code") or f"HTTP_{r.status_code}"),
                               str(body.get("message") or r.text[:300]), body.get("details"))
        return r.json() if r.content else None

    # ---------------------------------------------------------------- E1 Data (read-only for E3)
    def list_datasets(self, project_id: str) -> List[Dict[str, Any]]:
        return self.call("E1", "GET", "/datasets", params={"project_id": project_id})

    def dataset_version(self, dataset_version_id: str) -> Dict[str, Any]:
        return self.call("E1", "GET", f"/dataset-versions/{dataset_version_id}")

    def dataset_profile(self, dataset_id: str, dataset_version_id: str) -> Dict[str, Any]:
        return self.call("E1", "GET", f"/datasets/{dataset_id}/profile", params={"dataset_version_id": dataset_version_id})

    def preprocessing_recommendations(self, dataset_version_id: str, task: str, target: Optional[str]) -> Dict[str, Any]:
        return self.call("E1", "POST", "/preprocessing/recommendations",
                         json={"dataset_version_id": dataset_version_id, "task": task, "target": target})

    def preprocessing_catalog(self) -> List[Dict[str, Any]]:
        return self.call("E1", "GET", "/preprocessing/catalog")

    def validate_preprocessing(self, dataset_version_id: str, steps: List[Dict[str, Any]], target: Optional[str]) -> Dict[str, Any]:
        return self.call("E1", "POST", "/preprocessing/validate",
                         json={"dataset_version_id": dataset_version_id, "spec": {"steps": steps}, "target": target})

    def save_preprocessing_spec(self, dataset_version_id: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self.call("E1", "POST", "/preprocessing/specs",
                         json={"dataset_version_id": dataset_version_id, "spec": {"steps": steps}})

    def preprocessing_spec(self, spec_id: str) -> Dict[str, Any]:
        return self.call("E1", "GET", f"/preprocessing/specs/{spec_id}")

    def preview_preprocessing(self, spec_id: str) -> Dict[str, Any]:
        return self.call("E1", "POST", f"/preprocessing/specs/{spec_id}/preview", json={})

    def run_stat_test(self, dataset_version_id: str, test_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("E1", "POST", f"/dataset-versions/{dataset_version_id}/stat-tests/{test_id}", json=body)

    def knowledge_algorithms(self) -> List[Dict[str, Any]]:
        return self.call("E1", "GET", "/knowledge/algorithms")

    def knowledge_documents(self) -> List[Dict[str, Any]]:
        return self.call("E1", "GET", "/knowledge/documents")

    # ---------------------------------------------------------------- Admin (shared declarations)
    def admin_catalog(self) -> Dict[str, Any]:
        return self.call("ADMIN", "GET", "/admin/catalog")

    def admin_get(self, kind: str, id_: str) -> Dict[str, Any]:
        return self.call("ADMIN", "GET", f"/admin/{kind}/{id_}")

    def admin_create(self, kind: str, doc: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("ADMIN", "POST", f"/admin/{kind}", json=doc)

    def admin_delete(self, kind: str, id_: str) -> None:
        self.call("ADMIN", "DELETE", f"/admin/{kind}/{id_}")

    def admin_test_component(self, id_: str, inputs: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("ADMIN", "POST", f"/admin/components/{id_}/test", json={"inputs": inputs, "params": params})

    # ---------------------------------------------------------------- E2 Training (read-only for E3)
    def model_catalog(self, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.call("E2", "GET", "/models/catalog", params={"task": task} if task else None)

    def experiments(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.call("E2", "GET", "/experiments", params={"project_id": project_id} if project_id else None)

    def experiment(self, run_id: str) -> Dict[str, Any]:
        return self.call("E2", "GET", f"/experiments/{run_id}")

    # ---------------------------------------------------------------- E4 Studio (drafts + validation only)
    def node_types(self) -> Dict[str, Any]:
        return self.call("E4", "GET", "/catalog/node-types")

    def list_workflows(self, project_id: str) -> List[Dict[str, Any]]:
        return self.call("E4", "GET", "/workflows", params={"project_id": project_id})

    def workflow(self, workflow_id: str) -> Dict[str, Any]:
        return self.call("E4", "GET", f"/workflows/{workflow_id}")

    def workflow_version(self, workflow_id: str, version_id: str) -> Dict[str, Any]:
        return self.call("E4", "GET", f"/workflows/{workflow_id}/versions/{version_id}")

    def create_workflow(self, project_id: str, name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("E4", "POST", "/workflows", json={"project_id": project_id, "name": name, "spec": spec, "origin": "ai"})

    def create_version(self, workflow_id: str, parent_version_id: str, spec: Dict[str, Any], label: str) -> Dict[str, Any]:
        return self.call("E4", "POST", f"/workflows/{workflow_id}/versions",
                         json={"parent_version_id": parent_version_id, "spec": spec, "label": label, "origin": "ai"})

    def create_from_template(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("E4", "POST", "/workflows/from-template", json=body)

    def create_approval(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.call("E4", "POST", "/approvals", json=body)

    def list_approvals(self) -> List[Dict[str, Any]]:
        return self.call("E4", "GET", "/approvals")

    def create_execution(self, workflow_version_id: str, approval_ids: List[str], *, idempotency_key: str,
                         reuse_from_execution_id: Optional[str] = None) -> Dict[str, Any]:
        """E4 is the only executor: it re-checks every approval (policy) and refuses with 403 APPROVAL_REQUIRED."""
        body = {"workflow_version_id": workflow_version_id, "approval_ids": approval_ids,
                "reuse_from_execution_id": reuse_from_execution_id}
        return self.call("E4", "POST", "/executions", json=body, headers={"Idempotency-Key": idempotency_key})

    def list_executions(self, workflow_id: str) -> List[Dict[str, Any]]:
        return self.call("E4", "GET", "/executions", params={"workflow_id": workflow_id})

    def execution(self, execution_id: str) -> Dict[str, Any]:
        return self.call("E4", "GET", f"/executions/{execution_id}")

    def validate(self, workflow_id: str, version_id: str) -> Dict[str, Any]:
        return self.call("E4", "POST", f"/workflows/{workflow_id}/versions/{version_id}/validate")
