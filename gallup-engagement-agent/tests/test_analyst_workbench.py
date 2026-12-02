"""Offline checks for the typed analyst, tool loop, and evidence-bound artifacts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from src.auth import HR, MANAGER
from src.tools.agent_dialogue import conversation_binding, conversation_for
from src.tools.analyst_artifacts import (
    ArtifactError, create_artifact, deck_slides, edit_deck, preview_and_pdf,
    remember_result, revise_artifact, workspace,
)
from src.tools.analyst_catalog import (
    AnalystContext, EvidenceUnavailable, available_catalog, execute,
)
from src.tools.analyst_runtime import run_turn
from src.tools.financial import Assumptions
from src.tools.insights import manager_brief


def data():
    rows = []
    for wave in (1, 2):
        for team, manager, department, offset in (("T001", "M001", "Sales", 0),
                                                  ("T002", "M002", "Operations", 1)):
            for person in range(6):
                row = {"wave": wave, "team_id": team, "manager_id": manager,
                       "department": department, "employee_id": f"{team}-{person}",
                       "left_voluntarily_12m": person == 0,
                       "unplanned_absence_days_6m": person % 3,
                       "performance_rating": 3 + offset / 2}
                row.update({f"Q{i:02d}": 3 + offset + (wave == 2) * 0.2
                            for i in range(1, 13)})
                row["Q04"] = 2 + offset + (wave == 2) * 0.2
                rows.append(row)
    return pd.DataFrame(rows)


def context(*, role=HR, team=None, frame=None, signature="upload-a"):
    frame = data() if frame is None else frame
    if role == MANAGER:
        frame = frame.loc[frame["team_id"].eq("T001")].copy()
    return AnalystContext(frame, None, None, Assumptions(headcount=len(frame)),
                          "hr" if role == HR else "M001", role, signature,
                          signature + ":scope", "M001" if role == MANAGER else None,
                          team)


def test_catalog_and_reportable_item_ranking():
    ctx = context(team="T001")
    assert "q12_items" in available_catalog(ctx)["operations"]
    result = execute(ctx, "q12_items", {"scope": "team", "id": "T001",
                                        "rank_by": "company_gap", "limit": 3})
    assert len(result["rows"]) == 3
    assert result["rows"][0]["gap"] <= result["rows"][-1]["gap"]
    assert all("company_score" in row for row in result["rows"])
    assert result["wave"] == 2


def test_small_item_and_team_cells_are_suppressed():
    frame = data()
    mask = frame["team_id"].eq("T001") & frame["wave"].eq(2)
    frame.loc[mask, "Q04"] = [1.0, 1.0, 1.0, 1.0, float("nan"), float("nan")]
    result = execute(context(team="T001", frame=frame), "q12_items",
                     {"scope": "team", "id": "T001"})
    assert "Q04" not in {row["item"] for row in result["rows"]}
    small = data().loc[lambda d: ~((d["team_id"] == "T001") & (d["wave"] == 2) &
                                    (d.index % 6 >= 4))]
    with pytest.raises(EvidenceUnavailable, match="respondents"):
        execute(context(team="T001", frame=small), "q12_items",
                {"scope": "team", "id": "T001"})


def test_manager_scope_and_financial_gate():
    ctx = context(role=MANAGER)
    with pytest.raises(EvidenceUnavailable, match="outside"):
        execute(replace(ctx, df=data()), "metrics", {"scope": "team", "id": "T001"})
    with pytest.raises(EvidenceUnavailable):
        execute(ctx, "metrics", {"scope": "team", "id": "T002"})
    with pytest.raises(EvidenceUnavailable):
        execute(ctx, "financial_receipt", {"measure": "total_people_cost"})
    result = execute(ctx, "q12_items", {"scope": "team", "id": "T001"})
    assert "company_score" not in result["rows"][0]
    assert "authorized_scope_score" in result["rows"][0]


def test_plan_basis_matches_manager_coach_for_same_team():
    ctx = context(team="T001")
    basis = execute(ctx, "coach_basis", {"team_id": "T001", "goal": "engagement"})
    coach = manager_brief(ctx.df, "T001", ctx.analysis)
    assert basis["values"]["focus"] == coach["focus"]
    assert basis["values"]["actions"] == coach["actions"]
    assert "not proven" in basis["caveat"]


def test_receipt_and_held_out_series():
    ctx = context()
    receipt = execute(ctx, "financial_receipt", {"measure": "voluntary_turnover"})
    assert receipt["values"]["result"] == pytest.approx(
        receipt["values"]["leavers"] * ctx.assumptions.cost_per_leaver)
    series = execute(ctx, "series", {"measure": "unplanned_absence",
                                     "group_by": "department"})
    assert {row["department"] for row in series["rows"]} == {"Sales", "Operations"}
    performance = execute(context(team="T001"), "metrics", {
        "measure": "performance_rating", "scope": "team", "id": "T001"})
    assert performance["values"]["value"] == 3
    assert "Descriptive" in performance["caveat"]


def test_artifact_revisions_keep_data_and_custom_deck_is_separate():
    thread = {}
    result = execute(context(), "series", {"measure": "q12_average", "group_by": "wave"})
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            x="wave", y="value", chart_type="line")
    before = dict(workspace(thread)["results"][result["result_id"]])
    revise_artifact(thread, chart["artifact_id"], chart_type="bar")
    assert chart["spec"]["chart_type"] == "bar"
    assert workspace(thread)["results"][result["result_id"]] == before
    with pytest.raises(ArtifactError):
        revise_artifact(thread, chart["artifact_id"], y="invented_value")
    deck = edit_deck(thread, action="new", name="HR update")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    table = create_artifact(thread, kind="table", result_id=result["result_id"])
    edit_deck(thread, action="add", artifact_id=table["artifact_id"])
    edit_deck(thread, action="move", index=[2, 1])
    assert deck["slides"][0]["artifact_id"] == table["artifact_id"]
    edit_deck(thread, action="slide_title", index=1, title="Revised evidence")
    assert deck["slides"][0]["title"] == "Revised evidence"
    edit_deck(thread, action="remove", index=1)
    assert len(deck_slides(thread)) == 2
    previews, pdf = preview_and_pdf(thread, ctx=context())
    assert previews and pdf.startswith(b"%PDF")
    assert deck["name"] == "HR update"


class Call:
    def __init__(self, name, arguments, ident="call-1"):
        import json
        self.id = ident
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments))

    def model_dump(self, **_):
        return {"id": self.id, "type": "function",
                "function": {"name": self.function.name,
                             "arguments": self.function.arguments}}


def scripted_client(*messages):
    responses = [SimpleNamespace(choices=[SimpleNamespace(message=m)]) for m in messages]
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return responses.pop(0)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                           calls=calls)


def model_message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def test_model_retrieves_then_corrects_unsupported_number():
    ctx, thread = context(), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"measure": "q12_average"}})]),
        model_message(content="The score is 999."),
        model_message(content="The Overview reports the current average Q12 score."),
    )
    reply = run_turn(ctx, thread, "How is Q12?", client=client)
    assert reply["mode"] == "ai"
    assert "999" not in reply["answer"]
    assert "999" not in str(thread.get("turns"))
    assert len(client.calls) == 3


def test_unassessed_zero_match_claim_is_rejected_after_one_correction():
    ctx, thread = context(), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "rank_teams",
                                                   "arguments": {"basis": "heatmap"}})]),
        model_message(content="No teams qualify for Priority."),
        model_message(content="No teams qualify for Priority."),
    )
    reply = run_turn(ctx, thread, "Explain this heatmap", client=client)
    assert reply["mode"] == "verified"
    assert "No teams qualify" not in reply["answer"]
    assert "No teams qualify" not in str(thread.get("turns"))
    assert len(client.calls) == 3


def test_second_verification_failure_keeps_only_grounded_fallback():
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"measure": "q12_average"}})]),
        model_message(content="The score is 999."),
        model_message(content="The verified score is 998."),
    )
    thread = {}
    reply = run_turn(context(), thread, "What is the average Q12 score?", client=client)
    assert reply["mode"] == "verified"
    assert "999" not in reply["answer"] and "998" not in reply["answer"]
    assert "999" not in str(thread) and "998" not in str(thread)
    assert thread["failed"]["question"] == "What is the average Q12 score?"
    assert len(client.calls) == 3  # one answer and one correction, never a third draft


def test_failed_retrieval_cannot_become_an_unverified_answer():
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"measure": "q12_average",
                                                                 "wave": 999}})]),
        model_message(content="The score is 999 in wave 999."),
    )
    thread = {}
    reply = run_turn(context(), thread, "What happened in wave 999?", client=client)
    assert reply["mode"] == "verified"
    assert "The score is 999" not in reply["answer"]
    assert "The score is 999" not in str(thread)
    assert "wave" in reply["answer"].lower()


def test_failed_team_plan_uses_deterministic_coach_basis():
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "coach_basis",
                                                   "arguments": {"team_id": "T001", "goal": "engagement"}})]),
        model_message(content="Focus on Q99 and guarantee savings of 999."),
        model_message(content="Q98 will definitely improve the team."),
    )
    thread = {}
    reply = run_turn(context(team="T001"), thread, "Draft an engagement plan", client=client)
    assert reply["mode"] == "verified"
    assert reply["answer"].startswith("Draft for discussion")
    focus = manager_brief(context().df, "T001")["focus"]
    assert focus["item"] in reply["answer"]
    assert "Q99" not in reply["answer"] and "Q98" not in reply["answer"]


def test_causal_and_other_team_claims_are_withheld():
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "q12_items",
                                                   "arguments": {"scope": "team", "id": "T001"}})]),
        model_message(content="T002 causes this team's engagement to fall."),
        model_message(content="T002 proves what will happen."),
    )
    thread = {}
    reply = run_turn(context(team="T001"), thread, "What do the items show?", client=client)
    assert reply["mode"] == "verified"
    assert "T002" not in reply["answer"]
    assert "T002" not in str(thread)


def test_provider_failure_keeps_task_and_hides_exception():
    class Broken:
        def create(self, **_):
            raise RuntimeError("secret endpoint and credential details")

    client = SimpleNamespace(chat=SimpleNamespace(completions=Broken()))
    thread = {}
    reply = run_turn(context(), thread, "What changed?", client=client)
    assert reply["mode"] == "verified"
    assert "secret" not in reply["answer"]
    assert thread["failed"]["question"] == "What changed?"


def test_multiturn_chart_revision_and_two_custom_decks():
    ctx, thread = context(), {"turns": []}
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    first = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "series", "arguments":
                                                   {"measure": "q12_average", "group_by": "wave"}})]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart", "result_id": result["result_id"],
                                                        "chart_type": "line", "x": "wave", "y": "value"})]),
        model_message(content="I made a reportable Q12 chart from Overview."))
    answer = run_turn(ctx, thread, "Show Q12 across waves as a graph", client=first)
    assert answer["mode"] == "ai" and len(answer["artifacts"]) == 1
    artifact_id = answer["artifacts"][0]
    second = scripted_client(
        model_message(tool_calls=[Call("revise_artifact", {"artifact_id": artifact_id,
                                                           "chart_type": "bar"})]),
        model_message(content="The chart is now a bar chart."))
    revised = run_turn(ctx, thread, "Make that a bar chart", client=second)
    assert revised["mode"] == "ai"
    assert workspace(thread)["artifacts"][artifact_id]["spec"]["chart_type"] == "bar"
    third = scripted_client(
        model_message(tool_calls=[Call("edit_deck", {"action": "new", "name": "HR review"})]),
        model_message(tool_calls=[Call("edit_deck", {"action": "add", "artifact_id": artifact_id})]),
        model_message(content="The chart is in your custom HR review deck."))
    assert run_turn(ctx, thread, "Add it to a new HR deck", client=third)["mode"] == "ai"
    first_deck = workspace(thread)["active_deck"]
    fourth = scripted_client(
        model_message(tool_calls=[Call("edit_deck", {"action": "new", "name": "Executive update"})]),
        model_message(content="I created your Executive update deck."))
    assert run_turn(ctx, thread, "Make a different executive deck", client=fourth)["mode"] == "ai"
    assert workspace(thread)["active_deck"] != first_deck
    assert len(workspace(thread)["decks"]) == 2


def test_stale_wave_and_missing_outcomes_are_specific():
    ctx = context()
    with pytest.raises(EvidenceUnavailable, match="wave"):
        execute(ctx, "metrics", {"measure": "q12_average", "wave": 99})
    frame = data().drop(columns=["performance_rating", "left_voluntarily_12m"])
    with pytest.raises(EvidenceUnavailable, match="unavailable"):
        execute(context(frame=frame), "metrics", {"measure": "performance_rating"})
    no_outcomes = frame.drop(columns=["unplanned_absence_days_6m"])
    unavailable = execute(context(frame=no_outcomes), "financial_receipt",
                          {"measure": "total_people_cost"})
    assert unavailable["availability"] == "unassessable"


def test_held_out_change_forecast_and_methodology_queries():
    ctx = context()
    change = execute(ctx, "change", {"kind": "items", "before": 1, "after": 2})
    assert change["rows"] and change["source"] == "Trends"
    method = execute(ctx, "methodology", {"name": "forecast"})
    assert "backtest" in method["values"]["description"]
    unavailable = execute(ctx, "forecast", {})
    assert unavailable["availability"] == "unassessable"
    assert "at least" in unavailable["values"]["reason"]


def test_changed_upload_recomputes_values_and_result_identity():
    first = execute(context(), "metrics", {"measure": "q12_average"})
    changed = data()
    changed.loc[changed["wave"].eq(2), "Q02"] += 1
    second = execute(context(frame=changed, signature="upload-b"), "metrics",
                     {"measure": "q12_average"})
    assert first["values"]["value"] != second["values"]["value"]
    assert first["result_id"] != second["result_id"]


def test_selected_team_wave_chart_can_compare_with_company_without_other_team_rows():
    ctx = context(team="T001")
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave",
                                     "compare_to": "company"})
    assert {row["scope"] for row in result["rows"]} == {"T001", "Company"}
    assert len(result["rows"]) == 4
    thread = {}
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            x="wave", y="value", color="scope", chart_type="line")
    from src.tools.analyst_artifacts import render_chart
    spec = render_chart(thread, chart).to_dict()
    plotted = next(iter(spec["datasets"].values()))
    assert [row["value"] for row in plotted] == [row["value"] for row in result["rows"]]


def test_existing_strategy_rule_supplies_ranked_team_table():
    starts = pd.DataFrame([
        {"team_id": "T001", "department": "Sales", "lists": 3,
         "why": "High turnover risk · Biggest opportunity"},
        {"team_id": "T002", "department": "Operations", "lists": 2,
         "why": "Biggest opportunity · Highest extra cost"},
    ])
    with patch("src.tools.analyst_catalog.build_action_story", return_value={"start_here": starts}):
        result = execute(replace(context(), analysis={"findings": pd.DataFrame(
            columns=["robustness_status", "outcome", "effect", "item"])}),
                         "rank_teams", {"limit": 3})
    assert result["source"] == "Strategy"
    assert len(result["rows"]) == 2
    assert all(row["suggested_action"] for row in result["rows"])
    assert "At least two" in result["rule"]


def test_binding_resets_upload_and_keeps_separate_team_threads():
    state = {"user_id": "hr", "role": HR, "scope_signature": "a:scope",
             "upload_signature": "a", "upload_identity": "first"}
    one = conversation_for(state, conversation_binding(state, team_id="T001"))
    two = conversation_for(state, conversation_binding(state, team_id="T002"))
    one["messages"].append({"role": "assistant", "content": "first team"})
    assert two["messages"] == []
    assert conversation_for(state, conversation_binding(state, team_id="T001")) is one
    state.update(upload_signature="b", upload_identity="second", scope_signature="b:scope")
    assert conversation_for(state, conversation_binding(state, team_id="T001"))["messages"] == []


def test_assumption_change_invalidates_financial_artifacts():
    state = {"user_id": "hr", "role": HR, "scope_signature": "a:scope",
             "upload_signature": "a", "upload_identity": "first"}
    old = conversation_for(state, conversation_binding(state, assumptions_signature="salary-a"))
    old["messages"].append({"role": "assistant", "content": "old estimate"})
    old["workbench"] = {"results": {"old": {}}, "artifacts": {}, "decks": {},
                         "active_deck": None}
    current = conversation_for(state, conversation_binding(state, assumptions_signature="salary-b"))
    assert current["messages"] == []
    assert "workbench" not in current
