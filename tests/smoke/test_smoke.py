from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient


def test_health_smoke():
    import api.routes as routes

    routes.settings = replace(routes.settings, enforce_localhost_only=False, validate_model_on_startup=False)
    client = TestClient(routes.app)
    resp = client.get('/health')

    assert resp.status_code == 200
    assert resp.json()['status'] == 'ok'


def test_dashboard_module_smoke_import():
    import ui.dashboard as dashboard

    assert callable(dashboard.main)
