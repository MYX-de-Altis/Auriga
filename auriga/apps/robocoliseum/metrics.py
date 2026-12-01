"""Read Auriga store telemetry of a local case without changing requests or interpreting prose."""
from __future__ import annotations

from pathlib import Path


def _identity(requested: str, responses: list[dict]) -> dict:
    labels = [row.get("model") for row in responses]
    known = [value for value in labels if isinstance(value, str) and value]
    return {"requested_model": requested, "reported_models": sorted(set(known)),
            "responses_with_reported_model": len(known),
            "response_model_coverage": {"reported": len(known), "responses": len(responses)},
            "model_label_status": ("mismatch" if any(value != requested for value in known) else
                                   "match" if known and len(known) == len(responses) else "unreported_or_partial"),
            "model_identity_scope": "provider-returned labels; not a verification of backend weights"}


def read_metrics(case: dict, run_dir: str | Path) -> dict:
    if case.get("native_validation"):
        return {"telemetry_available": True, "model_calls": 0, "model_response_count": 0,
                "model_call_scope": "controller_only", "control_model_calls": 0, "evaluator_model_calls": None,
                "requested_model": None, "reported_models": [], "model_label_status": "not_applicable",
                "configured_model": case["budgets"]["model"], "source": "scripted_native_validation"}
    path = Path(run_dir)
    from auriga.core.storage.store import open_read_store
    root = path / 'policy'
    if not (root / 'events.sqlite').is_file():
        return {"telemetry_available": False, "requested_model": case["budgets"]["model"],
                "reported_models": [], "model_response_count": None}
    with open_read_store(root) as store:
        meter = store.read_state('runtime', 'model_requests', {}) or {}
        native = store.read_state('runtime', 'native_episode', {}) or {}
        responses, cursor = [], 0
        while page := store.events_by_type(('model.model_request_finished',), after=cursor):
            responses.extend(row['payload'] for row in page)
            cursor = page[-1]['server_seq']
        delivered = [row for row in responses if row.get('response_status') == 'completed']
        result = dict(telemetry_available=True, source='Auriga sealed Store',
            http_attempt_count=meter.get('http_attempt_count'), model_response_count=meter.get('completed_calls'),
            native_action_rows_confirmed=native.get('native_action_count'),
            model_tool_call_count=len(store.records('tool_call')),
            token_usage=store.read_state('runtime', 'token_usage'))
        result.update(_identity(case['budgets']['model'], [{'model': row.get('served_model')} for row in delivered]))
        return result
