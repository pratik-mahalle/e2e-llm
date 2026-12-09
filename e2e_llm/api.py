"""Thin client for the E2E Networks MyAccount API.
Docs: https://docs.e2enetworks.com/api/myaccount/"""
import os

import requests

BASE_URL = "https://api.e2enetworks.com/myaccount/api/v1"


class E2EError(RuntimeError):
    pass


class E2EClient:
    def __init__(self, api_key, auth_token, project_id, location="Delhi",
                 base_url=BASE_URL, session=None):
        self.api_key = api_key
        self.auth_token = auth_token
        self.project_id = str(project_id)
        self.location = location
        self.base_url = base_url.rstrip("/")
        self.s = session or requests.Session()

    @classmethod
    def from_env(cls, location=None):
        missing = [k for k in ("E2E_API_KEY", "E2E_AUTH_TOKEN", "E2E_PROJECT_ID")
                   if not os.environ.get(k)]
        if missing:
            raise E2EError(
                "Missing " + ", ".join(missing) + ". Create an API token in MyAccount "
                "(API in the side menu) and export E2E_API_KEY, E2E_AUTH_TOKEN, E2E_PROJECT_ID.")
        return cls(os.environ["E2E_API_KEY"], os.environ["E2E_AUTH_TOKEN"],
                   os.environ["E2E_PROJECT_ID"],
                   location or os.environ.get("E2E_LOCATION", "Delhi"),
                   base_url=os.environ.get("E2E_API_BASE", BASE_URL))

    def creds(self):
        """What a node needs to delete itself."""
        return {"E2E_API_KEY": self.api_key, "E2E_AUTH_TOKEN": self.auth_token,
                "E2E_PROJECT_ID": self.project_id, "E2E_LOCATION": self.location}

    def _req(self, method, path, params=None, json=None):
        q = {"apikey": self.api_key, "project_id": self.project_id, "location": self.location}
        q.update(params or {})
        r = self.s.request(method, f"{self.base_url}{path}", params=q, json=json,
                           headers={"Authorization": f"Bearer {self.auth_token}"}, timeout=60)
        try:
            body = r.json()
        except ValueError:
            body = {}
        code = body.get("code", r.status_code) if isinstance(body, dict) else r.status_code
        if r.status_code >= 400 or (isinstance(code, int) and code >= 400):
            msg = ""
            if isinstance(body, dict):
                msg = body.get("message") or body.get("errors") or ""
            raise E2EError(f"{method} {path} -> HTTP {r.status_code}: {msg or r.text[:300]}")
        return body.get("data") if isinstance(body, dict) else body

    # --- endpoints -----------------------------------------------------
    def list_plans(self, **filters):
        """OS plans (GET /images/). Filters: os, osversion, category."""
        return self._req("GET", "/images/", params={k: v for k, v in filters.items() if v}) or []

    def create_node(self, body):
        data = self._req("POST", "/nodes/", json=body)
        return data[0] if isinstance(data, list) else data

    def get_node(self, node_id):
        return self._req("GET", f"/nodes/{node_id}/")

    def list_nodes(self):
        return self._req("GET", "/nodes/", params={"page_no": 1, "per_page": 500}) or []

    def delete_node(self, node_id):
        return self._req("DELETE", f"/nodes/{node_id}/")


def is_gpu_plan(p):
    plan = (p.get("plan") or "").upper()
    specs = p.get("specs") or {}
    return bool(specs.get("gpu_card_details")) or plan.startswith(("GPU-", "GDC-", "GDC3-"))
