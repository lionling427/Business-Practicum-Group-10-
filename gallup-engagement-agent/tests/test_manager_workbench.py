"""Offline checks for the team-scoped Manager Ask AI and custom Board deck.

No live Azure credential is used: the provider is either reported as unconfigured
or replaced by a scripted client.
"""

from dataclasses import replace
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import src.tools.manager_workbench as mw
from src.auth import ALL_MY_TEAMS, MANAGER, scoped_frame
from src.tools.agent_dialogue import conversation_for
from src.tools.analyst_artifacts import (
    ArtifactError, deck_slides, edit_deck, export_pptx, preview_and_pdf, revise_artifact, workspace,
)
from src.tools.analyst_catalog import EvidenceUnavailable, execute, revalidate_result
from src.tools.analyst_runtime import MANAGER_SYSTEM
from src.tools.financial import Assumptions
from src.tools.manager_coaching import manager_coaching_brief
from tests.test_analyst_workbench import Call, model_message, scripted_client


def upload(manager_teams=("T001",)):
    """Three waves; T001/T009 belong to M001, T002 to another Manager."""
    rows = []
    owners = {team: "M001" for team in manager_teams} | {"T002": "M002"}
    for wave in (1, 2, 3):
        for index, (team, manager) in enumerate(owners.items()):
            for person in range(7):
                row = {"wave": wave, "team_id": team, "manager_id": manager,
                       "department": "Sales", "employee_id": f"{team}-E{person}",
                       "responded": 1,
                       "left_voluntarily_12m": int(person == 0 and wave < 3) if wave < 3 else None,
                       "unplanned_absence_days_6m": person % 3 if wave < 3 else None}
                row.update({f"Q{i:02d}": 2 + (i + person + wave + index) % 4 for i in range(1, 13)})
                rows.append(row)
    return pd.DataFrame(rows)


def state_for(manager_teams=("T001",), selection=ALL_MY_TEAMS, *, user="M001", signature="upload-A"):
    raw = upload(manager_teams)
    teams = tuple(sorted(manager_teams))
    df = scoped_frame(raw, "M001", teams, selection)
    return {"authenticated": True, "role": MANAGER, "manager_id": "M001", "user_id": user,
            "uploaded_data": df, "authorized_team_ids": teams,
            "selected_manager_scope": selection, "upload_signature": signature,
            "upload_identity": signature + "-id", "scope_signature": f"{signature}:{user}:{selection}",
            "assumptions": Assumptions(headcount=len(df)), "uploaded_analysis": None}


@pytest.fixture
def offline():
    with patch.object(mw, "provider_configured", return_value=False):
        yield


# PROCESS 1 – AUTHORIZED TEAM

def test_single_team_defaults_and_unauthorized_team_is_refused():
    state = state_for()
    assert mw.resolve_manager_team(state) == "T001"
    assert mw.resolve_manager_team(state, "T002") is None
    with pytest.raises(EvidenceUnavailable):
        mw.manager_context(state, "T002")
    assert mw.manager_team_options({**state, "role": "HR"}) == ()
    assert mw.manager_team_options({**state, "authenticated": False}) == ()


def test_multiple_teams_require_a_choice_among_authorized_teams_only():
    state = state_for(("T001", "T009"))
    assert mw.manager_team_options(state) == ("T001", "T009")
    assert mw.resolve_manager_team(state) is None
    assert mw.resolve_manager_team(state, "t009") == "T009"
    assert mw.resolve_manager_team(state, "T002") is None
    narrowed = state_for(("T001", "T009"), "T009")
    assert mw.manager_team_options(narrowed) == ("T009",)
    # A granted team that this Manager does not own in the upload is excluded.
    assert mw.manager_team_options({**state, "authorized_team_ids": ("T001", "T002")}) == ("T001",)


def test_catalog_blocks_company_department_other_team_and_org_rules():
    state = state_for(("T001", "T009"))
    ctx = mw.manager_context(state, "T001")
    for operation, arguments in (
            ("metrics", {"scope": "company"}), ("metrics", {"scope": "team", "id": "T009"}),
            ("metrics", {"scope": "department", "id": "Sales"}),
            ("series", {"group_by": "team"}), ("rank_teams", {"basis": "strategy"}),
            ("team_evidence", {}), ("section", {"name": "overview"}),
            ("group_risk", {}), ("data_health", {}), ("q12_items", {"scope": "company"})):
        with pytest.raises(EvidenceUnavailable):
            execute(ctx, operation, arguments)
    # Even if another manager's rows reached the context, every operation is refused.
    with pytest.raises(EvidenceUnavailable, match="outside"):
        execute(replace(ctx, df=upload(("T001",))), "metrics", {"scope": "team", "id": "T001"})


# PROCESS 2 – MANAGER ASK AI

def test_team_question_returns_grounded_answer_with_source(offline):
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    thread = conversation_for(state, mw.manager_binding(state, "T001"))
    reply = mw.manager_turn(ctx, thread, "What are our lowest-scoring Q12 questions?")
    assert reply["results"] and reply["results"][0]["operation"] == "q12_items"
    assert "**Finding (observed):**" in reply["answer"]
    assert "**Inference:**" in reply["answer"] and "**Suggested action:**" in reply["answer"]
    assert "_Source: Act" in reply["answer"]
    assert reply["results"][0]["selected_team"] == "T001"
    assert revalidate_result(ctx, reply["results"][0])


@pytest.mark.parametrize("question", [
    "How do we compare to the company?", "Show me T002's scores", "Which department is lowest?",
    "How are the other teams doing?"])
def test_out_of_scope_questions_return_no_results(offline, question):
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    thread = conversation_for(state, mw.manager_binding(state, "T001"))
    reply = mw.manager_turn(ctx, thread, question)
    assert reply["results"] == []
    assert "outside your Manager view" in reply["answer"]
    assert "T002" not in reply["answer"]


def test_out_of_scope_is_refused_before_any_provider_call():
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    client = scripted_client()
    reply = mw.manager_turn(ctx, {}, "Compare us with the company", client=client)
    assert client.calls == [] and reply["results"] == []


def test_priority_and_weak_outcomes_are_honestly_unavailable(offline):
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    thread = {}
    priority = mw.manager_turn(ctx, thread, "Is my team Priority?")
    assert priority["answer"].startswith("**Unavailable:**") and not priority["results"]
    performance = mw.manager_turn(ctx, thread, "What is our performance rating?")
    assert performance["answer"].startswith("**Unavailable:**")


def test_forecast_is_labelled_as_modeled_not_observed(offline):
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    reply = mw.manager_turn(ctx, {}, "What does the engagement forecast say?")
    text = reply["answer"]
    assert reply["results"][0]["evidence_type"] == "prediction"
    assert ("Modeled estimate (not observed)" in text) or text.startswith("**Unavailable:**")


def test_plan_uses_the_same_focus_as_the_act_note(offline):
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    act = manager_coaching_brief(state["uploaded_data"], "T001")["focus"]
    reply = mw.manager_turn(ctx, {}, "Draft a plan for our Act focus")
    basis = reply["results"][0]
    assert basis["operation"] == "coach_basis"
    assert basis["values"]["focus"]["item"] == act["item"]
    assert f"({act['item']})" in reply["answer"]
    assert "no effect is promised" in reply["answer"]
    assert "company" not in basis["values"]["focus"]


def test_ai_path_uses_manager_guidance_and_cannot_reach_another_team():
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    thread = conversation_for(state, mw.manager_binding(state, "T001"))
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics", "arguments":
                                                    {"scope": "team", "id": "T002"}})]),
        model_message(tool_calls=[Call("retrieve", {"operation": "q12_items",
                                                    "arguments": {"rank_by": "lowest_score"}})]),
        model_message(content="Finding: the Act page shows the team's lowest Q12 questions. "
                              "Inference: this is descriptive. Suggested action: discuss it."),
    )
    reply = mw.manager_turn(ctx, thread, "Which Q12 questions are weakest?", client=client)
    assert MANAGER_SYSTEM.strip() in client.calls[0]["messages"][0]["content"]
    assert reply["mode"] == "ai"
    assert all(r["selected_team"] == "T001" for r in reply["results"])
    assert "T002" not in str(workspace(thread)["results"])


def test_stored_thread_is_bound_to_account_upload_scope_team_and_wave():
    state = state_for(("T001", "T009"))
    first = conversation_for(state, mw.manager_binding(state, "T001"))
    first["messages"].append({"role": "user", "content": "hello"})
    assert conversation_for(state, mw.manager_binding(state, "T001")) is first
    assert conversation_for(state, mw.manager_binding(state, "T009")) is not first
    for change in ({"upload_signature": "upload-B"}, {"scope_signature": "other"},
                   {"user_id": "M999"}):
        other = {**state, **change}
        assert mw.manager_binding(other, "T001") != mw.manager_binding(state, "T001")
    later = {**state, "uploaded_data": state["uploaded_data"].loc[lambda d: d["wave"] < 3]}
    assert mw.manager_binding(later, "T001") != mw.manager_binding(state, "T001")


# PROCESS 3 – CUSTOM BOARD DECK

def deck_with_presets(state, keys=("q12_items", "q12_trend", "change", "coach_basis")):
    ctx = mw.manager_context(state, "T001")
    thread = {}
    edit_deck(thread, action="new", name="Team T001 update")
    for key in keys:
        artifact = mw.add_preset(thread, ctx, key)
        edit_deck(thread, action="add", artifact_id=artifact["artifact_id"])
    return ctx, thread


def test_deck_exports_only_current_team_aggregates():
    ctx, thread = deck_with_presets(state_for())
    statuses = mw.slide_status(thread, ctx)
    assert mw.exportable(statuses) and {s["status"] for s in statuses} == {"current"}
    slides = deck_slides(thread, ctx=ctx)
    text = repr([{k: v for k, v in s.items() if k != "chart"} for s in slides])
    assert "T001-E" not in text and "employee_id" not in text and "T002" not in text
    previews, pdf = preview_and_pdf(thread, "Team T001", ctx=ctx)
    assert pdf.startswith(b"%PDF") and len(previews) == len(slides)
    assert export_pptx(thread, "Team T001", ctx=ctx)[:2] == b"PK"


def test_slide_stays_pinned_until_explicit_update():
    ctx, thread = deck_with_presets(state_for(), ("q12_items",))
    artifact_id = workspace(thread)["decks"][workspace(thread)["active_deck"]]["slides"][0]["artifact_id"]
    pinned = workspace(thread)["decks"][workspace(thread)["active_deck"]]["slides"][0]["version_id"]
    revise_artifact(thread, artifact_id, title="Edited title", chart_type="point")
    deck = workspace(thread)["decks"][workspace(thread)["active_deck"]]
    assert deck["slides"][0]["version_id"] == pinned
    assert mw.slide_status(thread, ctx)[0]["status"] == "update_available"
    edit_deck(thread, action="update_slide", index=1)
    assert deck["slides"][0]["version_id"] != pinned
    assert mw.slide_status(thread, ctx)[0]["status"] == "current"


@pytest.mark.parametrize("change", [
    {"upload_signature": "upload-B"}, {"scope_signature": "other-scope"},
    {"selected_team": "T009"}, {"user_id": "M999"},
])
def test_stale_or_unauthorized_slides_block_preview_and_export(change):
    ctx, thread = deck_with_presets(state_for(), ("q12_items",))
    changed = replace(ctx, **change)
    statuses = mw.slide_status(thread, changed)
    assert not mw.exportable(statuses) and statuses[0]["status"] == "stale"
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=changed)
    with pytest.raises(ArtifactError):
        export_pptx(thread, ctx=changed)


def test_changed_assumptions_retire_the_deck_to_a_refreshable_manifest():
    from src.tools.agent_dialogue import DECK_MANIFEST_KEY
    from src.tools.analyst_artifacts import refresh_manifest
    state = state_for()
    ctx = mw.manager_context(state, "T001")
    thread = conversation_for(state, mw.manager_binding(state, "T001"))
    edit_deck(thread, action="new", name="Deck")
    edit_deck(thread, action="add", artifact_id=mw.add_preset(thread, ctx, "q12_items")["artifact_id"])
    state["assumptions"] = Assumptions(headcount=1, avg_salary=1)
    fresh = conversation_for(state, mw.manager_binding(state, "T001"))
    assert fresh is not thread and not workspace(fresh)["decks"]
    manifest = state[DECK_MANIFEST_KEY][0]
    assert manifest["context"] == "T001" and "rows" not in str(manifest)
    refresh_manifest(fresh, mw.manager_context(state, "T001"), manifest)
    assert mw.exportable(mw.slide_status(fresh, mw.manager_context(state, "T001")))
    with pytest.raises(ArtifactError):
        refresh_manifest({}, replace(mw.manager_context(state, "T001"), user_id="M999"), manifest)


def test_changed_wave_or_rule_version_makes_slides_stale():
    state = state_for()
    ctx, thread = deck_with_presets(state, ("q12_items",))
    earlier = replace(ctx, df=state["uploaded_data"].loc[lambda d: d["wave"] < 3])
    assert mw.slide_status(thread, earlier)[0]["status"] == "stale"
    with patch.dict("src.tools.result_contract.RULE_VERSIONS", {"q12_items": 99}):
        assert mw.slide_status(thread, ctx)[0]["status"] == "stale"


# PROCESS 4 – PAGE

def tools_page(teams, selection):
    import streamlit as st
    from src.manager_views import render
    from src.tools.data_ingestion import validate_uploaded_data
    from tests.test_manager_workbench import state_for
    state = state_for(teams, selection)
    st.session_state.update(state, uploaded_validation=validate_uploaded_data(state["uploaded_data"]))
    render({"title": "Tools", "icon": ":material/build:"})


def test_tools_page_single_team_ask_and_deck_offline(offline):
    at = AppTest.from_function(tools_page, args=(("T001",), ALL_MY_TEAMS), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any(s.key == "manager_tools_team" for s in at.selectbox)
    assert any("Team T001" in c.value for c in at.caption)
    at.chat_input(key="manager_chat_input").set_value("What changed since the last survey?").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Finding (observed)" in m.value for m in at.markdown)
    assert any("Based on" in e.label for e in at.expander)
    at.button(key="manager_add_preset").click().run()
    assert not at.exception
    assert any("Chart library" in m.value for m in at.markdown)


def test_tools_page_multi_team_selector_lists_only_authorized_teams():
    at = AppTest.from_function(tools_page, args=(("T001", "T009"), ALL_MY_TEAMS),
                               default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert list(at.selectbox(key="manager_tools_team").options) == ["T001", "T009"]
