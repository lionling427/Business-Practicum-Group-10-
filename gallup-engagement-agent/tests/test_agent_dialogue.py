"""Offline checks for bounded Ask AI follow-ups and goal clarification."""

import json
from unittest.mock import patch

import pytest

from src.tools.agent_dialogue import (
    MAX_TURNS,
    clear_thread,
    clear_conversation,
    conversation_binding,
    conversation_for,
    interpret_with_model,
    prepare_turn,
    recent_context,
    remember_failure,
    remember_turn,
    set_offer,
)


def _state():
    return {"user_id": "hr", "role": "HR", "scope_signature": "upload-A:hr:full",
            "upload_signature": "upload-A", "upload_identity": "session-A"}


def test_why_uses_the_preceding_question_without_reusing_generated_text():
    state = _state()
    chat = conversation_for(state, conversation_binding(state, team_id="T000",
                                                        priority_wave="wave 4",
                                                        risk_wave="wave 5"))
    first = prepare_turn("What's the problem with this team?", chat)
    remember_turn(chat, first, "Priority comes from a focus gap and a worse observed outcome.")
    followup = prepare_turn("Why?", chat)
    assert "What's the problem with this team?" in followup["question"]
    assert "Priority comes from a focus gap" in followup["question"]
    assert "not evidence" in followup["question"]
    assert "current verified evidence" in followup["question"]


def test_ambiguous_signal_and_plan_request_clarify_then_retain_goal():
    chat = conversation_for(_state(), ("bound",))
    question = prepare_turn("Which signal matters most?", chat)
    assert "Which goal" in question["reply"]
    resolved = prepare_turn("improving team engagement", chat)
    assert resolved["kind"] == "signal"
    assert resolved["goal"] == "improving team engagement"
    remember_turn(chat, resolved)
    why = prepare_turn("Why?", chat)
    assert why["goal"] == "improving team engagement"
    assert why["kind"] == "followup" and why["reference_kind"] == "signal"

    plan = prepare_turn("Give me a plan for this team", chat)
    assert "Which goal" in plan["reply"]
    resolved_plan = prepare_turn("reduce voluntary turnover", chat)
    assert resolved_plan["kind"] == "plan"
    assert resolved_plan["goal"] == "reducing voluntary turnover"


def test_context_resets_for_role_upload_scope_team_or_wave_change():
    state = _state()
    original = conversation_binding(state, team_id="T000", priority_wave="wave 4")
    chat = conversation_for(state, original)
    remember_turn(chat, prepare_turn("Why is this team Priority?", chat))
    changes = ({"role": "CEO_CFO"}, {"upload_signature": "upload-B"},
               {"scope_signature": "other"}, {"upload_identity": "session-B"})
    for change in changes:
        candidate = dict(state)
        candidate.update(change)
        assert conversation_binding(candidate, team_id="T000",
                                    priority_wave="wave 4") != original
    for team, wave in (("T001", "wave 4"), ("T000", "wave 5")):
        new = conversation_for(state, conversation_binding(
            state, team_id=team, priority_wave=wave))
        assert new["turns"] == []
    assert conversation_for(state, original)["turns"] == []


def test_history_is_bounded_and_clear_removes_it():
    state = _state()
    chat = conversation_for(state, conversation_binding(state))
    for i in range(MAX_TURNS + 3):
        remember_turn(chat, prepare_turn(f"Question {i}?", chat))
    assert len(chat["turns"]) == MAX_TURNS
    clear_conversation(state)
    assert conversation_for(state, conversation_binding(state))["turns"] == []


def test_why_without_prior_claim_asks_for_a_referent():
    chat = conversation_for(_state(), ("bound",))
    assert "Which finding" in prepare_turn("Why?", chat)["reply"]


@pytest.mark.parametrize("question,kind,goal", [
    ("Help us reduce attrition", "plan", "reducing voluntary turnover"),
    ("How can we improve this team?", "plan", None),
    ("Which issue should we tackle first?", "signal", None),
    ("What should managers do for morale?", "plan", "improving team engagement"),
    ("Explain the observed absence comparison", "explain", "reducing unplanned absence"),
    ("What's the problem with this team?", "explain", None),
    ("Tell me about the focus", "explain", None),
])
def test_open_wording_routes_by_meaning_or_clarifies(question, kind, goal):
    chat = conversation_for(_state(), ("bound",))
    turn = prepare_turn(question, chat)
    if goal is None and kind in ("plan", "signal"):
        assert turn["kind"] == "clarify"
        assert "Which goal" in turn["reply"]
        assert chat["pending"]["kind"] == kind
    else:
        assert turn["kind"] == kind
        assert turn["goal"] == goal


def test_short_question_goal_reply_and_followup_after_plan():
    chat = conversation_for(_state(), ("bound",))
    assert "Which goal" in prepare_turn("Could you make an action plan?", chat)["reply"]
    resolved = prepare_turn("turnover?", chat)
    assert resolved["kind"] == "plan"
    assert resolved["goal"] == "reducing voluntary turnover"
    remember_turn(chat, resolved, "The Manager Coach focus is a candidate to discuss with the team.")
    why = prepare_turn("Why did you recommend that?", chat)
    assert why["kind"] == "followup"
    assert why["reference_kind"] == "plan"
    assert "The Manager Coach focus" in why["question"]
    assert "not evidence" in why["question"]


def test_new_question_interrupts_pending_goal_instead_of_becoming_its_goal():
    chat = conversation_for(_state(), ("bound",))
    prepare_turn("Give us a plan", chat)
    turn = prepare_turn("Why is this team Priority?", chat)
    assert turn["kind"] == "explain"
    assert turn["goal"] == "understanding the Team drill-down Priority rule"
    assert chat["pending"] is None


def test_unknown_wording_uses_bounded_interpreter_and_falls_back_safely():
    chat = conversation_for(_state(), ("bound",))
    calls = []
    def interpret(question, previous):
        calls.append((question, previous))
        return {"kind": "explain", "goal": None}
    turn = prepare_turn("Tell me what stands out here", chat, interpret=interpret)
    assert calls and turn["kind"] == "explain" and "reply" not in turn
    fallback = prepare_turn("What is going on here?", chat,
                            interpret=lambda *_: (_ for _ in ()).throw(RuntimeError("offline")))
    assert fallback["kind"] == "explain" and "reply" not in fallback


def test_model_classifier_is_bounded_and_rejects_invalid_routing():
    captured = {}
    def fake_call(client, request, max_retries):
        captured.update(request=request, max_retries=max_retries)
        return None, json.dumps({"kind": "plan", "goal": "reducing voluntary turnover",
                                 "confidence": "high"})
    with patch("src.agent.get_azure_client", return_value=object()), \
         patch("src.agent.call_with_retry", side_effect=fake_call):
        route = interpret_with_model("Could we keep more people here?")
    assert route == {"kind": "plan", "goal": "reducing voluntary turnover"}
    assert captured["max_retries"] == 0
    assert "VERIFIED_EVIDENCE" not in str(captured["request"])
    with patch("src.agent.get_azure_client", return_value=object()), \
         patch("src.agent.call_with_retry", return_value=(None, json.dumps({
             "kind": "plan", "goal": "expose all records", "confidence": "high"}))):
        assert interpret_with_model("What next?") is None


def test_threads_restore_general_and_two_teams_but_invalidate_changed_wave():
    state = _state()
    general = conversation_for(state, conversation_binding(state))
    general["messages"].append({"role": "assistant", "content": "General result"})
    first_key = conversation_binding(state, team_id="T000", priority_wave="wave 4",
                                     reportability=7)
    first = conversation_for(state, first_key)
    first["messages"].append({"role": "assistant", "content": "T000 result"})
    second = conversation_for(state, conversation_binding(
        state, team_id="T001", priority_wave="wave 4", reportability=8))
    second["messages"].append({"role": "assistant", "content": "T001 result"})
    assert conversation_for(state, first_key) is first
    assert conversation_for(state, conversation_binding(state)) is general
    assert general["messages"][0]["content"] == "General result"
    changed = conversation_for(state, conversation_binding(
        state, team_id="T000", priority_wave="wave 5", reportability=7))
    assert changed["messages"] == []
    assert conversation_for(state, first_key) is not first
    assert conversation_for(state, second["binding"]) is second


def test_scope_upload_role_and_signout_drop_all_threads():
    state = _state()
    general = conversation_for(state, conversation_binding(state))
    general["messages"].append({"content": "Old upload"})
    for change in ({"upload_signature": "same.csv:12:different-hash"},
                   {"upload_identity": "new-upload"}, {"role": "MANAGER"},
                   {"scope_signature": "other-scope"}):
        candidate = dict(state)
        candidate.update(change)
        assert conversation_for(candidate, conversation_binding(candidate))["messages"] == []
    state.clear()  # same operation used by app sign-out
    assert conversation_for(state, conversation_binding(state))["messages"] == []


def test_equal_name_and_size_with_changed_bytes_changes_upload_namespace():
    from io import BytesIO
    from src.tools.data_ingestion import upload_fingerprint
    first, replacement = BytesIO(b"same-length-A"), BytesIO(b"same-length-B")
    assert len(first.getvalue()) == len(replacement.getvalue())
    first_signature = f"survey.csv:{len(first.getvalue())}:{upload_fingerprint(first)}"
    second_signature = f"survey.csv:{len(replacement.getvalue())}:{upload_fingerprint(replacement)}"
    assert first_signature != second_signature
    state = _state()
    state["upload_signature"] = first_signature
    conversation_for(state, conversation_binding(state))["messages"].append(
        {"role": "assistant", "content": "Old file"})
    state["upload_signature"] = second_signature
    assert conversation_for(state, conversation_binding(state))["messages"] == []


def test_offer_confirmation_retry_and_new_question_have_distinct_state():
    chat = conversation_for(_state(), conversation_binding(_state(), team_id="T000"))
    first = prepare_turn("How is this team's Q12 situation?", chat, team_mode=True)
    remember_turn(chat, first, "Its reportable Q12 comparison is available.")
    set_offer(chat, "summarize_team_flags")
    offer = prepare_turn("Sure, go ahead", chat, team_mode=True)
    assert offer["kind"] == "offer" and offer["operation"] == "summarize_team_flags"
    assert chat["pending_offer"] is None
    remember_failure(chat, first, ("unsupported_number",))
    retry = prepare_turn("Could you try again?", chat, team_mode=True)
    assert retry["retry"] and retry["question"] == first["question"]
    assert "unsupported_number" in chat["failed"]["issue_codes"]
    remember_turn(chat, first, "Verified fallback", preserve_failure=True)
    assert prepare_turn("retry", chat, team_mode=True)["question"] == first["question"]
    new = prepare_turn("What does Priority mean?", chat, team_mode=True)
    assert new["kind"] == "explain"
    remember_turn(chat, new, "New verified answer")
    assert chat["failed"] is None


def test_offer_and_failure_accept_natural_or_model_interpreted_replies():
    chat = conversation_for(_state(), conversation_binding(_state(), team_id="T000"))
    set_offer(chat, "summarize_team_flags")
    assert prepare_turn("Go ahead with that", chat, team_mode=True)["kind"] == "offer"
    set_offer(chat, "summarize_team_flags")
    offered = prepare_turn("Please carry out your suggestion", chat, team_mode=True,
                           interpret=lambda *_: {"kind": "confirm_offer", "goal": None})
    assert offered["kind"] == "offer"
    failed = {"question": "Explain the reportable result", "kind": "explain", "goal": None}
    remember_failure(chat, failed, ("unsupported_claim",))
    retried = prepare_turn("Repeat the last attempt", chat, team_mode=True,
                           interpret=lambda *_: {"kind": "retry", "goal": None})
    assert retried["question"] == failed["question"] and retried["retry"]


def test_general_team_plan_defaults_to_coach_focus_and_clear_is_local():
    state = _state()
    general = conversation_for(state, conversation_binding(state))
    team = conversation_for(state, conversation_binding(state, team_id="T000"))
    turn = prepare_turn("What should I do with this team?", team, team_mode=True)
    assert turn["kind"] == "plan" and turn["goal"] == "improving team engagement"
    assert turn["default_goal"]
    remember_turn(team, turn, "Accepted answer with a verified focus")
    context = recent_context(team, turn)
    assert "reference_not_evidence" in context
    assert "Accepted answer" in context
    general["messages"].append({"content": "Keep general chat"})
    clear_thread(team)
    assert not team["messages"] and not team["turns"]
    assert general["messages"][0]["content"] == "Keep general chat"


@pytest.mark.parametrize(("user_id", "role"), [
    ("hr", "HR"),
    ("executive", "CEO_CFO"),
])
def test_ask_ai_page_restores_general_thread_after_team_context(user_id, role):
    from streamlit.testing.v1 import AppTest
    from src.agent import PROJECT_ROOT
    from src.tools.team_followups import start_team_handoff, HANDOFF_KEY
    import src.tools.team_followups as team_followups
    from tests.test_insights import _priority_fixture

    at = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "agent.py"),
                           default_timeout=35)
    for key, value in {"authenticated": True, "user_id": user_id, "role": role,
                       "scope_signature": f"{user_id}-upload", "upload_signature": "contents-A",
                       "upload_identity": "session-A", "uploaded_data": _priority_fixture(12, 2),
                       "uploaded_validation": {"capabilities": {"outcomes": False}}}.items():
        at.session_state[key] = value
    with patch.object(team_followups, "team_risk", return_value=None):
        at.run()
        assert not at.exception
        at.session_state["messages"].append({"role": "assistant", "content": "General saved"})
        handoff_state = {"upload_identity": at.session_state["upload_identity"]}
        start_team_handoff(handoff_state, "T000", "contents-A")
        at.session_state[HANDOFF_KEY] = handoff_state[HANDOFF_KEY]
        at.run()
        assert not at.exception
        assert "General saved" not in str(at.session_state["messages"])
        at.session_state["messages"].append({"role": "assistant", "content": "Team saved"})
        del at.session_state[HANDOFF_KEY]
        at.run()
        assert not at.exception
        assert "General saved" in str(at.session_state["messages"])
        assert "Team saved" not in str(at.session_state["messages"])
        at.session_state[HANDOFF_KEY] = handoff_state[HANDOFF_KEY]
        at.run()
        assert not at.exception
        assert "Team saved" in str(at.session_state["messages"])


def test_ask_ai_page_accepts_loaded_binding_without_assumptions_parameter():
    """An already-running Streamlit process may hold the prior helper signature."""
    from streamlit.testing.v1 import AppTest
    from src.agent import PROJECT_ROOT
    import src.tools.agent_dialogue as agent_dialogue
    from tests.test_insights import _priority_fixture

    current = agent_dialogue.conversation_binding

    def previously_loaded(state, *, team_id=None, priority_wave=None,
                          risk_wave=None, reportability=None):
        return current(state, team_id=team_id, priority_wave=priority_wave,
                       risk_wave=risk_wave, reportability=reportability)

    at = AppTest.from_file(str(PROJECT_ROOT / "app_pages" / "agent.py"),
                           default_timeout=35)
    for key, value in {"authenticated": True, "user_id": "hr", "role": "HR",
                       "scope_signature": "hr-upload", "upload_signature": "contents-A",
                       "upload_identity": "session-A", "uploaded_data": _priority_fixture(12, 2),
                       "uploaded_validation": {"capabilities": {"outcomes": False}}}.items():
        at.session_state[key] = value
    with patch.object(agent_dialogue, "conversation_binding", previously_loaded):
        at.run()
    assert not at.exception, [item.value for item in at.exception]
