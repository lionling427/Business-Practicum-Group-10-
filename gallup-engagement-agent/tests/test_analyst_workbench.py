"""Offline checks for the typed analyst, tool loop, and evidence-bound artifacts."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import json
import io

import pandas as pd
import pytest
from pptx import Presentation

from src.auth import CEO_CFO, HR, MANAGER
from src.tools.agent_dialogue import conversation_binding, conversation_for
from src.tools.analyst_artifacts import (
    ArtifactError, create_artifact, deck_pdf, deck_pptx, deck_previews, deck_slides,
    edit_deck, preview_and_pdf,
    remember_result, render_chart, revise_artifact, workspace,
)
from src.tools.analyst_catalog import (
    AnalystContext, EvidenceUnavailable, available_catalog, execute,
)
from src.tools.analyst_runtime import (
    _issue_code, _issue_message, _request_issues, _request_spec, run_turn,
)
from src.tools.financial import Assumptions
from src.tools.insights import manager_brief
from src.tools.manager_basis import manager_coaching_brief
from src.tools.manager_deck import seed_manager_deck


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
    with pytest.raises(EvidenceUnavailable, match="outside Manager scope"):
        execute(ctx, "team_evidence", {"team_id": "T001"})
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


def test_manager_plan_basis_matches_act_focus_and_actions():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    basis = execute(ctx, "coach_basis", {"team_id": "T001"})
    act = manager_coaching_brief(ctx.df, "T001", ctx.analysis)
    assert basis["values"]["focus"] == act["focus"]
    assert basis["values"]["actions"] == act["actions"]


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


def test_plan_draft_keeps_goal_evidence_practices_and_export_label():
    ctx, thread = context(team="T001"), {}
    basis = execute(ctx, "coach_basis", {"team_id": "T001", "goal": "improve engagement"})
    remember_result(thread, basis)
    plan = create_artifact(thread, kind="plan", result_id=basis["result_id"],
                           title="Team discussion draft", goal="improve engagement",
                           action_indices=[1, 2])
    assert plan["spec"]["label"] == "Draft — requires user confirmation"
    assert plan["spec"]["focus"] == basis["values"]["focus"]
    assert plan["spec"]["practices"] == basis["values"]["actions"][:2]
    assert plan["spec"]["evidence"]["wave"] == basis["wave"]
    assert "not a proven" in plan["spec"]["limitations"]
    edit_deck(thread, action="new", name="Team review")
    edit_deck(thread, action="add", artifact_id=plan["artifact_id"])
    slide = deck_slides(thread, ctx=ctx)[1]
    assert slide["lead"] == "Draft — requires user confirmation"
    assert any("Goal: improve engagement" in line for line in slide["bullets"])
    assert any("Practice basis:" in line for line in slide["bullets"])
    assert any("Limits:" in line for line in slide["bullets"])
    previews, pdf = preview_and_pdf(thread, ctx=ctx)
    assert previews and pdf.startswith(b"%PDF")
    from pypdf import PdfReader
    exported_text = PdfReader(io.BytesIO(pdf)).pages[1].extract_text()
    assert "requires user confirmation" in exported_text
    assert "improve engagement" in exported_text
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(ctx, upload_signature="different-upload"))


def test_data_changing_chart_revision_preserves_pinned_slide_until_updated():
    ctx, thread = context(), {}
    score = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    turnover = execute(ctx, "series", {"measure": "voluntary_turnover", "group_by": "wave"})
    remember_result(thread, score)
    remember_result(thread, turnover)
    chart = create_artifact(thread, kind="chart", result_id=score["result_id"],
                            chart_type="line", x="wave", y="value")
    edit_deck(thread, action="new", name="Review")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    pinned = workspace(thread)["decks"][workspace(thread)["active_deck"]]["slides"][0]["version_id"]
    revised = revise_artifact(thread, chart["artifact_id"], result_id=turnover["result_id"],
                              chart_type="bar")
    assert revised["result_id"] == turnover["result_id"]
    assert revised["version_id"] != pinned
    assert "q12_average" in deck_slides(thread, ctx=ctx)[1]["lead"]
    edit_deck(thread, action="update_slide", index=1, artifact_id=chart["artifact_id"])
    assert "voluntary_turnover" in deck_slides(thread, ctx=ctx)[1]["lead"]
    prior = revised["version_id"]
    with pytest.raises(ArtifactError):
        revise_artifact(thread, chart["artifact_id"], result_id=score["result_id"], y="missing")
    assert chart["version_id"] == prior


def test_table_revision_changes_wave_only_with_a_fresh_result_id():
    ctx, thread = context(), {}
    earlier = execute(ctx, "q12_items", {"scope": "company", "wave": 1, "limit": 3})
    later = execute(ctx, "q12_items", {"scope": "company", "wave": 2, "limit": 3})
    remember_result(thread, earlier)
    remember_result(thread, later)
    table = create_artifact(thread, kind="table", result_id=earlier["result_id"])
    old_version = table["version_id"]
    revise_artifact(thread, table["artifact_id"], result_id=later["result_id"])
    assert table["result_id"] == later["result_id"]
    assert table["version_id"] != old_version
    assert table["versions"][old_version]["result_id"] == earlier["result_id"]


def test_plan_rejects_non_coach_source_and_unverified_goal():
    ctx, thread = context(team="T001"), {}
    metric = execute(ctx, "metrics", {"measure": "q12_average", "scope": "team", "id": "T001"})
    basis = execute(ctx, "coach_basis", {"team_id": "T001", "goal": "engagement"})
    remember_result(thread, metric)
    remember_result(thread, basis)
    with pytest.raises(ArtifactError):
        create_artifact(thread, kind="plan", result_id=metric["result_id"])
    with pytest.raises(ArtifactError):
        create_artifact(thread, kind="plan", result_id=basis["result_id"], goal="retention")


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


@pytest.mark.parametrize("question", [
    "How are we doing on engagement?",
    "Give me the current organization Q12 picture.",
    "What does the latest survey say about the average score?",
])
def test_varied_questions_use_model_selected_app_result(question):
    client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "explain", "relation": "new"})]),
        model_message(tool_calls=[Call("retrieve", {
            "operation": "metrics", "arguments": {"measure": "q12_average"}})]),
        model_message(content="The current average Q12 result is available in Overview."))
    reply = run_turn(context(), {}, question, client=client)
    assert reply["mode"] == "ai"
    assert [result["operation"] for result in reply["results"]] == ["metrics"]


def test_followup_restores_active_result_after_page_navigation():
    state = {"user_id": "hr", "role": HR, "scope_signature": "scope-a",
             "upload_signature": "upload-a", "upload_identity": "content-a"}
    binding = conversation_binding(state)
    thread = conversation_for(state, binding)
    first = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "explain", "relation": "new"})]),
        model_message(tool_calls=[Call("retrieve", {
            "operation": "metrics", "arguments": {"measure": "q12_average"}})]),
        model_message(content="Overview has the current average Q12 result."))
    assert run_turn(context(), thread, "How is Q12?", client=first)["mode"] == "ai"
    assert conversation_for(state, binding) is thread  # same signed-in upload after navigation
    second = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "explain", "relation": "continue"})]),
        model_message(tool_calls=[Call("retrieve", {
            "operation": "metrics", "arguments": {"measure": "q12_average"}})]),
        model_message(content="That result describes the current average Q12 score."))
    assert run_turn(context(), thread, "Why?", client=second)["mode"] == "ai"
    sent = json.loads(second.calls[0]["messages"][1]["content"])
    reference = sent["active_task_reference_not_evidence"]
    assert reference["fresh_authorized_result_selectors"][0]["operation"] == "metrics"
    assert reference["last_displayed_claim_not_evidence"].startswith("Overview")
    assert len(thread["turns"]) == 2


def test_multi_result_answer_and_unrelated_new_task_replaces_referent():
    ctx, thread = context(), {}
    client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "compare", "relation": "new"})]),
        model_message(tool_calls=[
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "q12_average"}}, "score"),
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "engaged_share"}}, "share")]),
        model_message(content="Overview contains both the Q12 average and engaged share."))
    assert run_turn(ctx, thread, "Compare the two engagement measures", client=client)["mode"] == "ai"
    assert len(thread["active_task"]["result_references"]) == 2
    next_client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "methodology", "relation": "new"})]),
        model_message(tool_calls=[Call("retrieve", {"operation": "methodology",
                                                    "arguments": {"name": "engagement"}})]),
        model_message(content="The methodology section describes how Q12 is scored."))
    assert run_turn(ctx, thread, "Explain the methodology instead", client=next_client)["mode"] == "ai"
    assert [ref["operation"] for ref in thread["active_task"]["result_references"]] == ["methodology"]


def test_combined_measures_require_retrieval_and_targeted_repair():
    ctx, thread = context(), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                    "arguments": {"measure": "q12_average"}})]),
        model_message(content="Overview reports the Q12 average and engaged share."),
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                    "arguments": {"measure": "engaged_share"}})]),
        model_message(content="Overview reports both the Q12 average and engaged share."))
    reply = run_turn(ctx, thread, "Compare average Q12 and percentage engaged", client=client)
    assert reply["mode"] == "ai"
    assert {result["measure"] for result in reply["results"]} == {
        "q12_average", "engaged_share"}
    assert any("every requested measure" in message.get("content", "")
               for message in client.calls[2]["messages"] if message["role"] == "user")


def test_second_failure_recovers_each_verified_measure_without_rejected_text():
    client = scripted_client(
        model_message(tool_calls=[
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "q12_average"}}, "score"),
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "engaged_share"}}, "share")]),
        model_message(content="The average is 999 and engaged share is 998."),
        model_message(content="The average is 997 and engaged share is 996."))
    thread = {}
    reply = run_turn(context(), thread, "Compare average Q12 and percentage engaged",
                     client=client)
    assert reply["mode"] == "verified"
    assert "q12_average" in reply["answer"] and "engaged_share" in reply["answer"]
    assert all(str(value) not in reply["answer"] for value in (999, 998, 997, 996))
    assert all(str(value) not in str(thread["turns"]) for value in (999, 998, 997, 996))
    assert thread["active_task"]["result_references"]


def test_wrong_measure_chart_is_withheld_and_not_kept_as_artifact():
    ctx, thread = context(), {}
    turnover = execute(ctx, "series", {"measure": "voluntary_turnover",
                                       "group_by": "wave"})
    client = scripted_client(
        model_message(tool_calls=[
            Call("retrieve", {"operation": "series", "arguments": {
                "measure": "q12_average", "group_by": "wave"}}, "score"),
            Call("retrieve", {"operation": "series", "arguments": {
                "measure": "voluntary_turnover", "group_by": "wave"}}, "turnover")]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart",
                                                         "result_id": turnover["result_id"],
                                                         "chart_type": "bar", "x": "wave",
                                                         "y": "value"})]),
        model_message(content="I made the Q12 chart."),
        model_message(content="The Q12 chart is ready."))
    reply = run_turn(ctx, thread, "Make a bar chart of average Q12", client=client)
    assert reply["mode"] == "verified"
    assert reply["artifacts"] == []
    assert not workspace(thread)["artifacts"]
    assert "voluntary_turnover" in reply["answer"]  # verified result, labeled honestly


def test_failed_component_cannot_be_hidden_by_a_successful_retrieval():
    client = scripted_client(
        model_message(tool_calls=[
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "q12_average"}}, "available"),
            Call("retrieve", {"operation": "metrics", "arguments": {
                "measure": "engaged_share", "wave": 999}}, "missing")]),
        model_message(content="Both results are available in wave 999."))
    reply = run_turn(context(), {}, "Compare average Q12 and percentage engaged",
                     client=client)
    assert reply["mode"] == "verified"
    assert "both results are available" not in reply["answer"].casefold()
    assert "q12_average" in reply["answer"]
    assert "999" not in reply["answer"]


def test_recovery_distinguishes_insufficient_manager_population():
    frame = data().loc[lambda d: ~((d["team_id"] == "T001") & (d["wave"] == 2) &
                                    (d.index % 6 >= 4))]
    ctx = replace(context(role=MANAGER, frame=frame), selected_team="T001")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                    "arguments": {"scope": "team", "id": "T001",
                                                                  "measure": "q12_average"}})]),
        model_message(content="This team's average is 4.9."))
    reply = run_turn(ctx, {}, "What is this team's Q12 average?", client=client)
    assert reply["mode"] == "verified" and not reply["results"]
    assert "too few reportable responses" in reply["answer"].casefold()
    assert "4.9" not in reply["answer"]


def test_forecast_and_modeled_value_claims_require_their_result_types():
    from src.tools.analyst_runtime import _evidence_type_issues
    observed = execute(context(), "metrics", {"measure": "q12_average"})
    assert _evidence_type_issues("The predicted score rises next wave.", [observed])
    assert _evidence_type_issues("The modeled savings opportunity is positive.", [observed])
    assert _evidence_type_issues("The average Q12 improved.", [observed])
    assert _evidence_type_issues("This is the lowest Q12 result.", [observed])
    assert not _evidence_type_issues("The observed Q12 average is available.", [observed])


def test_raw_result_json_is_rejected_and_repaired_as_plain_language():
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"measure": "q12_average"}})]),
        model_message(content='{"operation": "metrics", "values": {"value": 999}}'),
        model_message(content="Overview has the current Q12 average."))
    reply = run_turn(context(), {}, "How is the average Q12?", client=client)
    assert reply["mode"] == "ai"
    assert "{" not in reply["answer"] and "999" not in reply["answer"]


def test_clarification_goal_reply_uses_same_coach_focus_and_practices():
    ctx, thread = context(team="T001"), {}
    clarification = scripted_client(model_message(tool_calls=[Call(
        "ask_clarification", {"question": "Which goal should guide the draft?",
                              "reason": "Different goals change the interpretation."})]))
    reply = run_turn(ctx, thread, "Help this team", client=clarification)
    assert reply["answer"] == "Which goal should guide the draft?"
    assert thread["pending"]["original_request"] == "Help this team"
    brief = manager_brief(ctx.df, "T001", ctx.analysis)
    goal = "reduce attrition"
    client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "plan", "relation": "continue", "goal": goal})]),
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                    "arguments": {"measure": "voluntary_turnover",
                                                                  "scope": "team", "id": "T001"}})]),
        model_message(content=f"Draft a discussion around {brief['focus']['item']} and confirm "
                              "the next step with the team."))
    planned = run_turn(ctx, thread, goal, client=client)
    assert planned["mode"] == "ai"
    assert planned["results"][0]["operation"] == "coach_basis"
    assert planned["results"][0]["values"]["actions"] == brief["actions"]
    assert planned["results"][0]["values"]["goal_source"] == "user"
    assert "requires human confirmation" in planned["answer"]
    assert thread["pending"] is None


def test_model_can_create_plan_draft_and_place_it_in_custom_deck():
    ctx, thread = context(team="T001"), {}
    basis = execute(ctx, "coach_basis", {"team_id": "T001", "goal": "improve engagement"})
    focus = basis["values"]["focus"]["item"]
    client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {"intent": "plan", "relation": "new",
                                                          "goal": "improve engagement"})]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "plan",
                                                         "result_id": basis["result_id"],
                                                         "goal": "improve engagement",
                                                         "action_indices": [1, 2]})]),
        model_message(content=f"I drafted a discussion around {focus} for your review."))
    draft = run_turn(ctx, thread, "Draft a plan for this team", client=client)
    assert draft["mode"] == "ai" and len(draft["artifacts"]) == 1
    ident = draft["artifacts"][0]
    assert workspace(thread)["artifacts"][ident]["kind"] == "plan"
    add_client = scripted_client(
        model_message(tool_calls=[Call("edit_deck", {"action": "new", "name": "Team plan"})]),
        model_message(tool_calls=[Call("edit_deck", {"action": "add", "artifact_id": ident})]),
        model_message(content=f"The draft for {focus} is in the custom deck."))
    added = run_turn(ctx, thread, "Add that draft to a Board deck", client=add_client)
    assert added["mode"] == "ai"
    assert deck_slides(thread, ctx=ctx)[1]["lead"] == "Draft — requires user confirmation"


def test_model_revises_existing_chart_with_fresh_authorized_measure():
    ctx, thread = context(), {}
    first = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    second = execute(ctx, "series", {"measure": "voluntary_turnover", "group_by": "wave"})
    remember_result(thread, first)
    chart = create_artifact(thread, kind="chart", result_id=first["result_id"],
                            chart_type="line", x="wave", y="value")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "series",
                                                    "arguments": {"measure": "voluntary_turnover",
                                                                  "group_by": "wave"}})]),
        model_message(tool_calls=[Call("revise_artifact", {"artifact_id": chart["artifact_id"],
                                                           "result_id": second["result_id"],
                                                           "chart_type": "bar"})]),
        model_message(content="The chart now shows voluntary turnover by wave."))
    reply = run_turn(ctx, thread, "Change that chart to turnover across waves", client=client)
    assert reply["mode"] == "ai"
    assert reply["artifacts"] == [chart["artifact_id"]]
    assert chart["result_id"] == second["result_id"]
    assert chart["spec"]["chart_type"] == "bar"


def test_unsupported_revision_offers_supported_alternative_without_internal_error():
    ctx, thread = context(), {}
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            chart_type="line", x="wave", y="value")
    client = scripted_client(
        model_message(tool_calls=[Call("revise_artifact", {"artifact_id": chart["artifact_id"],
                                                           "y": "invented_field"})]),
        model_message(content="The revised chart is ready."))
    reply = run_turn(ctx, thread, "Put the unavailable field on that chart", client=client)
    assert reply["mode"] == "verified" and not reply["artifacts"]
    assert "available numeric fields" in reply["answer"]
    assert "invented_field" not in reply["answer"]


def test_rejected_data_revision_restores_prior_artifact_version():
    ctx, thread = context(), {}
    score = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    turnover = execute(ctx, "series", {"measure": "voluntary_turnover", "group_by": "wave"})
    remember_result(thread, score)
    remember_result(thread, turnover)
    chart = create_artifact(thread, kind="chart", result_id=score["result_id"],
                            chart_type="bar", x="wave", y="value")
    original = chart["version_id"]
    client = scripted_client(
        model_message(tool_calls=[Call("revise_artifact", {"artifact_id": chart["artifact_id"],
                                                           "result_id": turnover["result_id"]})]),
        model_message(content="The requested Q12 chart is revised."),
        model_message(content="The requested Q12 chart is revised."))
    reply = run_turn(ctx, thread, "Revise my Q12 average chart", client=client)
    assert reply["mode"] == "verified" and not reply["artifacts"]
    restored = workspace(thread)["artifacts"][chart["artifact_id"]]
    assert restored["version_id"] == original
    assert restored["result_id"] == score["result_id"]


def test_revision_rechecks_upload_and_artifact_limit():
    ctx, thread = context(), {}
    result = execute(ctx, "metrics", {"measure": "q12_average"})
    remember_result(thread, result)
    for index in range(20):
        create_artifact(thread, kind="finding", result_id=result["result_id"],
                        title=f"Finding {index}")
    with pytest.raises(ArtifactError, match="limit"):
        create_artifact(thread, kind="finding", result_id=result["result_id"])
    chart_ctx = context()
    other = {}
    series = execute(chart_ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    remember_result(other, series)
    chart = create_artifact(other, kind="chart", result_id=series["result_id"],
                            chart_type="line", x="wave", y="value")
    client = scripted_client(
        model_message(tool_calls=[Call("revise_artifact", {"artifact_id": chart["artifact_id"],
                                                           "chart_type": "bar"})]),
        model_message(content="The chart was updated."))
    reply = run_turn(replace(chart_ctx, upload_signature="new-upload"), other,
                     "Make that a bar chart", client=client)
    assert reply["mode"] == "verified" and not reply["artifacts"]
    assert "current authorized evidence" in reply["answer"]


@pytest.mark.parametrize("role", [HR, CEO_CFO])
def test_executive_roles_can_retrieve_reportable_selected_team_evidence(role):
    ctx = context(role=role, team="T001")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "team_evidence",
                                                    "arguments": {"team_id": "T001"}})]),
        model_message(content="The Team drill-down record separates observed Priority "
                              "from modeled Needs attention."))
    reply = run_turn(ctx, {}, "What does this team's watchlist show?", client=client)
    assert reply["results"][0]["operation"] == "team_evidence"
    assert reply["results"][0]["selected_team"] == "T001"
    assert "T002" not in reply["answer"]


def test_manager_tool_request_cannot_reveal_another_team():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "q12_items",
                                                    "arguments": {"scope": "team", "id": "T002"}})]),
        model_message(content="Team T002 has a strong Q12 average."))
    reply = run_turn(ctx, {}, "How is the other team's Q12?", client=client)
    assert reply["mode"] == "verified"
    assert reply["results"] == []
    assert "T002" not in reply["answer"]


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


def test_selected_team_attention_intent_requires_team_evidence():
    ctx, thread = context(team="T001"), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "team_evidence",
                                                    "arguments": {"team_id": "T001"}})]),
        model_message(content="Needs attention and Priority are separate current team signals."))
    reply = run_turn(
        ctx, thread, "Why does this team need attention?", client=client)
    assert reply["mode"] == "ai"
    assert [result["operation"] for result in reply["results"]] == [
        "team_evidence"]
    assert "needs attention" in reply["answer"].casefold()


def test_unverified_team_attention_answer_uses_team_evidence_fallback():
    ctx, thread = context(team="T001"), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "team_evidence",
                                                    "arguments": {"team_id": "T001"}})]),
        model_message(content="This team has 999 employees."),
        model_message(content="This team has 998 employees."))
    reply = run_turn(
        ctx, thread, "Why does this team need attention?", client=client)
    assert reply["mode"] == "verified"
    assert reply["results"][0]["operation"] == "team_evidence"
    assert "needs attention" in reply["answer"].casefold()
    assert "999" not in reply["answer"] and "998" not in reply["answer"]


def test_selected_team_chart_intent_uses_model_selected_tools():
    ctx, thread = context(team="T001"), {}
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "series",
                                                    "arguments": {"measure": "q12_average",
                                                                  "group_by": "wave"}})]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart",
                                                         "result_id": result["result_id"],
                                                         "chart_type": "line", "x": "wave",
                                                         "y": "value"})]),
        model_message(content="I created the reportable Q12 line chart."))
    reply = run_turn(
        ctx, thread,
        "Create a line chart of average Q12 for this team over the surveys.",
        client=client)
    assert reply["mode"] == "ai"
    assert reply["results"][0]["operation"] == "series"
    assert len(reply["artifacts"]) == 1
    artifact = workspace(thread)["artifacts"][reply["artifacts"][0]]
    assert artifact["spec"]["chart_type"] == "line"
    assert artifact["spec"]["x"] == "wave"
    assert artifact["spec"]["y"] == "value"


def test_chart_survives_failed_explanation_verification():
    ctx, thread = context(team="T001"), {}
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "series",
                                                    "arguments": {"measure": "q12_average",
                                                                  "group_by": "wave"}})]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart",
                                                         "result_id": result["result_id"],
                                                         "chart_type": "line", "x": "wave",
                                                         "y": "value"})]),
        model_message(content="The chart proves the score is 999."),
        model_message(content="The verified score is 998."))
    reply = run_turn(
        ctx, thread,
        "Create a line chart of average Q12 for this team over the surveys.",
        client=client)
    assert reply["mode"] == "verified"
    assert len(reply["artifacts"]) == 1
    assert reply["artifacts"][0] in workspace(thread)["artifacts"]
    assert "created the requested chart" in reply["answer"].casefold()


def test_forecast_result_appends_existing_prediction_for_generic_chart():
    base = data().loc[lambda frame: frame["wave"].eq(1)].copy()
    frame = pd.concat([
        base.assign(
            wave=wave,
            **{f"Q{i:02d}": base[f"Q{i:02d}"] + wave * 0.05
               for i in range(1, 13)})
        for wave in range(1, 6)
    ], ignore_index=True)
    ctx = context(team="T001", frame=frame)
    result = execute(
        ctx, "forecast", {"group": "team_id", "value": "T001"})
    assert result["availability"] == "available"
    assert len(result["rows"]) == 6
    assert result["rows"][-1]["is_forecast"]
    assert result["rows"][-1]["mean"] == result["values"]["forecast"]
    thread = {}
    remember_result(thread, result)
    artifact = create_artifact(
        thread, kind="chart", result_id=result["result_id"],
        chart_type="line", x="wave", y="mean")
    assert render_chart(thread, artifact).to_dict()
    dialogue = {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "forecast",
                                                    "arguments": {"group": "team_id",
                                                                  "value": "T001"}})]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart",
                                                         "result_id": result["result_id"],
                                                         "chart_type": "line", "x": "wave",
                                                         "y": "mean"})]),
        model_message(content="I created the Q12 history chart with the next-wave estimate."))
    reply = run_turn(
        ctx, dialogue,
        "Create a line chart of average Q12 over five surveys and add a sixth predicted survey.",
        client=client)
    assert reply["results"][0]["operation"] == "forecast"
    assert len(reply["artifacts"]) == 1


def test_manager_default_deck_is_current_team_only_and_exportable():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    thread = {}
    deck = seed_manager_deck(thread, ctx)
    assert deck["name"] == "Team T001 Board deck"
    assert deck["slides"]
    assert all(
        workspace(thread)["results"][artifact["result_id"]]["selected_team"]
        == "T001"
        for artifact in workspace(thread)["artifacts"].values())
    previews, pdf = preview_and_pdf(thread, ctx=ctx)
    assert previews and pdf.startswith(b"%PDF")
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(ctx, selected_team="T002"))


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


def test_coach_focus_uses_latest_survey_even_when_model_wave_is_older():
    frame = data()
    latest = frame["wave"].eq(2)
    frame.loc[latest, ["left_voluntarily_12m", "unplanned_absence_days_6m",
                       "performance_rating"]] = float("nan")
    ctx = replace(context(role=MANAGER, frame=frame), selected_team="T001")
    result = execute(ctx, "coach_basis", {"team_id": "T001"})
    assert result["wave"] == 2
    assert result["model_wave"] == 1
    assert result["respondents"] == 6
    assert result["values"]["focus_respondents"] == 6
    assert result["values"]["focus_survey_wave"] == 2
    assert result["values"]["outcomes_wave"] in {None, "wave 1"}


def test_latest_coach_focus_survives_absent_older_model_team():
    frame = data()
    frame = frame.loc[~(frame["wave"].eq(1) & frame["team_id"].eq("T001"))].copy()
    latest = frame["wave"].eq(2)
    frame.loc[latest, ["left_voluntarily_12m", "unplanned_absence_days_6m",
                       "performance_rating"]] = float("nan")
    ctx = replace(context(role=MANAGER, frame=frame), selected_team="T001")
    result = execute(ctx, "coach_basis", {"team_id": "T001"})
    assert result["wave"] == 2
    assert result["respondents"] == 6


def test_coach_focus_item_reporting_is_independent_of_outcome_wave_size():
    frame = data()
    frame = frame.loc[~(frame["wave"].eq(1) & frame["team_id"].eq("T001") &
                        frame["employee_id"].isin(["T001-4", "T001-5"]))].copy()
    latest = frame["wave"].eq(2)
    frame.loc[latest, ["left_voluntarily_12m", "unplanned_absence_days_6m",
                       "performance_rating"]] = float("nan")
    ctx = replace(context(role=MANAGER, frame=frame), selected_team="T001")
    assert execute(ctx, "coach_basis", {"team_id": "T001"})["respondents"] == 6
    frame.loc[latest & frame["team_id"].eq("T001"),
              [f"Q{i:02d}" for i in range(1, 13)]] = float("nan")
    with pytest.raises((EvidenceUnavailable, ValueError)):
        execute(replace(ctx, df=frame.loc[frame["team_id"].eq("T001")]),
                "coach_basis", {"team_id": "T001"})


def test_manager_deck_seed_is_atomic_and_retryable():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    thread = {}
    from src.tools import manager_deck
    original = manager_deck.execute

    def fail_late(scope, operation, arguments):
        if operation == "coach_basis":
            raise RuntimeError("private internal failure")
        return original(scope, operation, arguments)

    with patch.object(manager_deck, "execute", side_effect=fail_late):
        with pytest.raises(RuntimeError):
            seed_manager_deck(thread, ctx)
    assert not workspace(thread)["decks"]
    assert workspace(thread)["active_deck"] is None
    with patch.object(manager_deck, "deck_slides", side_effect=RuntimeError("bad render")):
        with pytest.raises(RuntimeError):
            seed_manager_deck(thread, ctx)
    assert not workspace(thread)["decks"]
    deck = seed_manager_deck(thread, ctx)
    assert deck["slides"]
    edit_deck(thread, action="rename", name="My edited deck")
    assert seed_manager_deck(thread, ctx)["name"] == "My edited deck"


def test_seed_records_optional_omission_and_preserves_deck():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    thread = {}
    deck = seed_manager_deck(thread, ctx)
    assert any(item["slide"] == "Q12 forecast" for item in deck["optional_omissions"])
    assert all(item["reason"] in {"unavailable_evidence", "insufficient_waves"}
               for item in deck["optional_omissions"])


def test_safe_issue_codes_and_typed_fallback_hide_internals():
    from src.tools.analyst_runtime import _verified_fallback
    assert _issue_code(EvidenceUnavailable("Team needs 5 respondents")) == "insufficient_population"
    assert _issue_code(RuntimeError("private credential")) == "unexpected_failure"
    assert "credential" not in _verified_fallback([], "question", ["unexpected_failure"])
    result = execute(context(), "metrics", {"measure": "q12_average"})
    answer = _verified_fallback([result], "question", ["provider_failure"])
    assert "{" not in answer and "}" not in answer
    assert "q12_average" in answer
    assert "secret" not in _issue_message("provider_failure")
    client = scripted_client(model_message(tool_calls=[Call(
        "retrieve", {"operation": "metrics", "arguments": {"measure": "q12_average"}})]))
    with patch("src.tools.analyst_runtime.execute", side_effect=RuntimeError("private stack detail")):
        reply = run_turn(context(), {}, "What is the score?", client=client)
    assert "private" not in reply["answer"]
    assert "temporarily unavailable" in reply["answer"]


def test_combined_chart_and_plan_still_checks_coach_focus():
    from src.tools.analyst_runtime import _plan_issues
    ctx = context(team="T001")
    basis = execute(ctx, "coach_basis", {"team_id": "T001"})
    assert _plan_issues("I made a chart and propose Q99 as the plan focus.", [basis])
    assert not _plan_issues(
        f"I made a chart and propose {basis['values']['focus']['item']} as the discussion focus.",
        [basis])


def test_combined_chart_plan_retries_wrong_focus_and_keeps_chart():
    ctx = context(team="T001")
    basis = execute(ctx, "coach_basis", {"team_id": "T001"})
    series = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    focus = basis["values"]["focus"]["item"]
    client = scripted_client(
        model_message(tool_calls=[
            Call("retrieve", {"operation": "series", "arguments": {
                "measure": "q12_average", "group_by": "wave"}}, "series-call"),
            Call("retrieve", {"operation": "coach_basis", "arguments": {
                "team_id": "T001"}}, "basis-call")]),
        model_message(tool_calls=[Call("make_artifact", {"kind": "chart",
                                                         "result_id": series["result_id"],
                                                         "chart_type": "line", "x": "wave",
                                                         "y": "value"})]),
        model_message(content="I made the chart. Plan: focus on Q99."),
        model_message(content=f"I made the chart. Draft a discussion around {focus}; "
                              "confirm the practice with the team before trying it."),
    )
    thread = {}
    reply = run_turn(ctx, thread,
                     "Chart average Q12 across waves and draft a team plan", client=client)
    assert reply["mode"] == "ai"
    assert reply["artifacts"]
    assert "Q99" not in reply["answer"] and "Q99" not in str(thread["turns"])
    assert any(r["operation"] == "coach_basis" for r in reply["results"])


def test_forecast_chart_has_distinct_predicted_mark_and_interval():
    base = data().loc[lambda frame: frame["wave"].eq(1)].copy()
    frame = pd.concat([base.assign(wave=wave) for wave in range(1, 6)], ignore_index=True)
    ctx = context(team="T001", frame=frame)
    result = execute(ctx, "forecast", {"group": "team_id", "value": "T001"})
    if result["availability"] != "available":
        pytest.skip("Fixture did not produce a reportable forecast")
    thread = {}
    remember_result(thread, result)
    artifact = create_artifact(thread, kind="chart", result_id=result["result_id"],
                               chart_type="line", x="wave", y="mean")
    spec = render_chart(thread, artifact).to_dict()
    assert "layer" in spec and len(spec["layer"]) == 4
    assert "Predicted" in str(spec)
    with pytest.raises(ArtifactError):
        create_artifact(thread, kind="chart", result_id=result["result_id"],
                        chart_type="bar", x="wave", y="mean")
    deck = edit_deck(thread, action="new", name="Forecast review")
    edit_deck(thread, action="add", artifact_id=artifact["artifact_id"])
    previews, pdf = preview_and_pdf(thread, ctx=ctx)
    assert deck["slides"] and previews and pdf.startswith(b"%PDF")
    pptx_slides = Presentation(io.BytesIO(deck_pptx(thread, ctx=ctx))).slides
    assert any(shape.has_chart for shape in pptx_slides[1].shapes)
    assert any("Predicted" in shape.text_frame.text and "interval" in shape.text_frame.text
               for shape in pptx_slides[1].shapes if shape.has_text_frame)


def test_role_catalog_and_explicit_request_dimensions():
    manager = replace(context(role=MANAGER), selected_team="T001")
    catalog = available_catalog(manager)
    assert "no company comparison" in catalog["scope"]
    assert "financial_receipt" not in catalog["operations"]
    with pytest.raises(EvidenceUnavailable):
        execute(manager, "series", {"measure": "q12_average", "group_by": "wave",
                                    "compare_to": "company"})
    paraphrases = ["Plot average Q12 across waves", "Visualize mean Q12 across surveys"]
    specs = [_request_spec(manager, question) for question in paraphrases]
    assert all(spec["measure"] == "q12_average" and
               spec["artifact_type"] == "chart" and
               spec["time_range"] == "across_waves" for spec in specs)
    explicit = _request_spec(manager, "Line chart of average Q12 from wave 1 to wave 2")
    assert explicit["chart_kind"] == "line"
    assert explicit["time_range"] == ("1", "2")
    assert _request_spec(manager, "Show the team trend")["measure"] is None
    executive = replace(context(role=CEO_CFO, team="T001"), user_id="executive")
    assert execute(executive, "metrics", {"scope": "team", "id": "T001",
                                          "measure": "q12_average"})["respondents"] == 6
    with pytest.raises(EvidenceUnavailable):
        execute(executive, "metrics", {"scope": "team", "id": "T002",
                                       "measure": "q12_average"})


def test_manager_multiteam_and_executive_artifact_paths_stay_authorized():
    frame = data()
    frame.loc[frame["team_id"].eq("T002"), "manager_id"] = "M001"
    manager = replace(context(role=MANAGER, frame=frame), df=frame,
                      selected_team="T002")
    own = execute(manager, "metrics", {"scope": "team", "id": "T002",
                                       "measure": "q12_average"})
    assert own["respondents"] == 6
    with pytest.raises(EvidenceUnavailable):
        execute(manager, "metrics", {"scope": "company", "measure": "q12_average"})
    executive = replace(context(role=CEO_CFO, team="T001"), user_id="executive")
    result = execute(executive, "series", {"measure": "q12_average", "group_by": "wave"})
    thread = {}
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            chart_type="line", x="wave", y="value")
    edit_deck(thread, action="new", name="Selected team")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    assert preview_and_pdf(thread, ctx=executive)[1].startswith(b"%PDF")
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(executive, selected_team="T002"))
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(executive, upload_signature="changed"))
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(executive, scope_signature="changed"))
    changed_wave = executive.df.copy()
    changed_wave.loc[changed_wave["wave"].eq(2), "Q04"] += 0.5
    with pytest.raises(ArtifactError):
        preview_and_pdf(thread, ctx=replace(executive, df=changed_wave))


def test_manager_rejected_company_tool_does_not_leak_into_fallback_or_context():
    ctx = replace(context(role=MANAGER), selected_team="T001")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"scope": "company",
                                                                 "measure": "q12_average"}})]),
        model_message(content="The company score is 999."),
    )
    thread = {}
    reply = run_turn(ctx, thread, "Show the company average", client=client)
    assert reply["mode"] == "verified"
    assert "999" not in reply["answer"]
    assert "999" not in str(thread)
    assert not reply["results"] and not reply["artifacts"]
    assert "no company comparison" in str(available_catalog(ctx)["operations"])


def test_materially_ambiguous_chart_request_asks_one_clarification():
    ctx = context()
    client = scripted_client(model_message(tool_calls=[Call(
        "ask_clarification", {"question": "Which measure should the chart show?",
                              "reason": "The measure changes the chart."})]))
    reply = run_turn(ctx, {}, "Please chart a trend", client=client)
    assert reply["mode"] == "verified"
    assert reply["answer"] == "Which measure should the chart show?"
    assert not reply["artifacts"] and not reply["results"]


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


def test_deck_preview_does_not_generate_download_and_click_revalidates():
    ctx, thread = context(), {}
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            chart_type="line", x="wave", y="value")
    edit_deck(thread, action="new", name="Review")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    with patch("src.tools.analyst_artifacts.to_pdf") as pdf_builder:
        assert deck_previews(thread, ctx=ctx)
        pdf_builder.assert_not_called()
        pdf_builder.return_value = b"%PDF-test"
        assert deck_pdf(thread, ctx=ctx) == b"%PDF-test"
        pdf_builder.assert_called_once()
    with pytest.raises(ArtifactError):
        deck_pdf(thread, ctx=replace(ctx, upload_signature="new-upload"))


def test_powerpoint_deck_has_editable_chart_and_draft_text():
    ctx, thread = context(team="T001"), {}
    series = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    basis = execute(ctx, "coach_basis", {"team_id": "T001"})
    remember_result(thread, series)
    remember_result(thread, basis)
    chart = create_artifact(thread, kind="chart", result_id=series["result_id"],
                            chart_type="line", x="wave", y="value")
    plan = create_artifact(thread, kind="plan", result_id=basis["result_id"])
    edit_deck(thread, action="new", name="Team review")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    edit_deck(thread, action="add", artifact_id=plan["artifact_id"])
    slides = Presentation(io.BytesIO(deck_pptx(thread, ctx=ctx))).slides
    assert len(slides) == 3
    assert any(shape.has_chart for shape in slides[1].shapes)
    assert not any(shape.shape_type == 13 for shape in slides[1].shapes)
    assert any("Draft" in shape.text_frame.text for shape in slides[2].shapes
               if shape.has_text_frame)
    with pytest.raises(ArtifactError):
        deck_pptx(thread, ctx=replace(ctx, upload_signature="changed"))


@pytest.mark.parametrize("role", [CEO_CFO, HR])
def test_end_to_end_executive_and_hr_answer_matches_authoritative_result(role):
    ctx = context(role=role)
    expected = execute(ctx, "metrics", {"measure": "q12_average"})
    client = scripted_client(
        model_message(tool_calls=[Call("declare_task", {
            "intent": "explain", "relation": "new"})]),
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                     "arguments": {"measure": "q12_average"}})]),
        model_message(content="The current reportable Q12 average comes from Overview."))
    reply = run_turn(ctx, {}, "What does the current engagement level look like?",
                     client=client)
    assert reply["mode"] == "ai"
    assert reply["results"][0]["result_id"] == expected["result_id"]
    assert reply["results"][0]["values"] == expected["values"]
    assert "employee_id" not in str(client.calls)


def test_end_to_end_manager_one_and_multiple_team_scope():
    single = replace(context(role=MANAGER), selected_team="T001")
    multi_frame = data()
    multi_frame.loc[multi_frame["team_id"].eq("T002"), "manager_id"] = "M001"
    multi = replace(context(role=MANAGER, frame=multi_frame), df=multi_frame,
                    selected_team=None)
    for ctx, args in (
        (single, {"scope": "team", "id": "T001", "measure": "q12_average"}),
        (multi, {"scope": "authorized_teams", "measure": "q12_average"}),
    ):
        expected = execute(ctx, "metrics", args)
        client = scripted_client(
            model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                       "arguments": args})]),
            model_message(content="This is the current authorized Q12 result."))
        reply = run_turn(ctx, {}, "How are the teams I manage doing?", client=client)
        assert reply["mode"] == "ai"
        assert reply["results"][0]["result_id"] == expected["result_id"]
        assert "company_score" not in str(reply["results"])
        if ctx is single:
            assert "T002" not in str(reply)


def test_end_to_end_step_limit_reports_limit_and_keeps_verified_evidence():
    ctx, thread = context(), {}
    first = Call("retrieve", {"operation": "metrics", "arguments": {
        "measure": "q12_average"}}, "first")
    extra = [Call("retrieve", {"operation": "metrics", "arguments": {
        "measure": "q12_average"}}, f"extra-{i}") for i in range(2, 7)]
    client = scripted_client(model_message(tool_calls=[first]),
                             model_message(tool_calls=extra))
    reply = run_turn(ctx, thread, "Please review several related results", client=client)
    assert reply["mode"] == "verified"
    assert "more steps" in reply["answer"]
    assert "q12_average" in reply["answer"]
    assert reply["results"]
    assert all("employee_id" not in str(result) for result in reply["results"])


def test_end_to_end_small_manager_team_wave_is_not_retrieved():
    frame = data().loc[lambda d: ~((d["team_id"] == "T001") &
                                      (d["wave"] == 2) & (d.index % 6 >= 4))]
    ctx = replace(context(role=MANAGER, frame=frame), selected_team="T001")
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "metrics",
                                                   "arguments": {"scope": "team", "id": "T001",
                                                                 "wave": 2,
                                                                 "measure": "q12_average"}})]),
        model_message(content="The score is 999."))
    reply = run_turn(ctx, {}, "What was our score in wave 2?", client=client)
    assert reply["mode"] == "verified" and not reply["results"]
    assert "999" not in reply["answer"] and "999" not in str(reply["artifacts"])
    assert "reportable" in reply["answer"] or "few" in reply["answer"]
