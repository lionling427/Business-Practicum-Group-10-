"""Identifier-only starting context for an authorized analytical view."""

from src.auth import CEO_CFO, HR
from src.tools.waves import model_wave


VIEW_QUERY_KEY = "engagai_view"
VIEW_STATE_KEY = "ask_ai_view_handoff"
VIEW_OPERATIONS = {
    "team_drilldown.heatmap": ("rank_teams.heatmap", "rank_teams", {"basis": "heatmap", "limit": 25}),
}


def accept_view_link(state, view_id, upload_identity, requested_wave):
    """A link selects a referent; it never grants access or carries results."""
    state.pop(VIEW_STATE_KEY, None)
    if (view_id not in VIEW_OPERATIONS or state.get("role") not in {CEO_CFO, HR}
            or not state.get("authenticated") or not state.get("upload_signature")
            or not state.get("user_id") or not state.get("scope_signature")
            or not state.get("upload_identity") or upload_identity != state["upload_identity"]
            or state.get("uploaded_data") is None
            or str(requested_wave) != str(model_wave(state["uploaded_data"]))):
        return False
    rule_id, operation, arguments = VIEW_OPERATIONS[view_id]
    state[VIEW_STATE_KEY] = {
        "view_id": view_id, "rule_id": rule_id,
        "operation": operation, "arguments": dict(arguments),
        "selected_entity": None, "filters": {},
        "requested_wave": requested_wave,
        "upload_identity": upload_identity,
        "upload_signature": state["upload_signature"],
        "role": state["role"],
        "user_id": state["user_id"],
        "scope_signature": state["scope_signature"],
    }
    return True


def current_view_handoff(state):
    handoff = state.get(VIEW_STATE_KEY)
    if not isinstance(handoff, dict):
        return None
    if (handoff.get("view_id") not in VIEW_OPERATIONS
            or state.get("role") not in {CEO_CFO, HR}
            or not state.get("authenticated")
            or handoff.get("role") != state.get("role")
            or handoff.get("user_id") != state.get("user_id")
            or handoff.get("scope_signature") != state.get("scope_signature")
            or handoff.get("upload_identity") != state.get("upload_identity")
            or handoff.get("upload_signature") != state.get("upload_signature")
            or state.get("uploaded_data") is None
            or str(handoff.get("requested_wave")) != str(model_wave(state["uploaded_data"]))):
        state.pop(VIEW_STATE_KEY, None)
        return None
    rule_id, operation, arguments = VIEW_OPERATIONS[handoff["view_id"]]
    if (handoff.get("rule_id") != rule_id or handoff.get("operation") != operation
            or handoff.get("arguments") != arguments):
        state.pop(VIEW_STATE_KEY, None)
        return None
    return handoff
