"""Page-result parity for Ask AI team rankings, bounded model context and charts.

Uploads are generated with arbitrary wave numbers, team counts and outcome
coverage; expectations are derived from the same page functions, never from a
demo file or a fixed wave.
"""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.auth import HR, MANAGER
from src.tools.analyst_artifacts import _chart_png, create_artifact, render_chart, workspace
from src.tools.analyst_catalog import AnalystContext, execute
from src.tools.analyst_runtime import MAX_RESULT_CHARS, model_view, requested_basis, run_turn
from src.tools.dashboard import heatmap_projection, team_watchlist
from src.tools.financial import Assumptions
from src.tools.insights import analysis_frame, team_scorecard
from src.tools.prediction import team_risk
from src.tools.waves import model_wave
from tests.test_analyst_workbench import Call, model_message, scripted_client


def make_upload(waves, outcomes, n_teams=30, people=6, seed=7, flat_outcomes=False):
    """outcomes: 'none' (survey only), 'partial' (turnover only) or 'full'."""
    rng = np.random.default_rng(seed)
    rows = []
    for wave in waves:
        for team in range(n_teams):
            for person in range(people):
                row = {"wave": wave, "team_id": f"X{team:04d}", "manager_id": f"MX{team:04d}",
                       "department": ("Ops", "Sales", "Finance")[team % 3],
                       "employee_id": f"P{team:04d}-{person}", "responded": 1}
                base = 1.8 + (team % 9) * 0.35
                row.update({f"Q{i:02d}": int(np.clip(round(base + rng.normal(0, 0.7)), 1, 5))
                            for i in range(1, 13)})
                observed = wave != waves[-1] or len(waves) == 1
                if outcomes in {"partial", "full"} and observed:
                    row["left_voluntarily_12m"] = (0 if flat_outcomes else
                                                   int(rng.random() < 0.08 + 0.3 * (team % 9 == 0)))
                if outcomes == "full" and observed:
                    row["unplanned_absence_days_6m"] = (1 if flat_outcomes else
                                                        int(rng.poisson(1 + 3 * (team % 9 == 0))))
                rows.append(row)
    frame = pd.DataFrame(rows)
    if outcomes == "partial":
        frame["unplanned_absence_days_6m"] = np.nan
    return frame


def ctx_for(frame, analysis=None, role=HR, team=None):
    return AnalystContext(frame, analysis, None, Assumptions(headcount=len(analysis_frame(frame))),
                          "hr" if role == HR else "MX0000", role, "upload", "upload:scope",
                          "MX0000" if role == MANAGER else None, team)


def page_watchlist(frame, analysis=None):
    """What Team drill-down shows, built from the page's own functions."""
    risks = {}
    for outcome, column in (("turnover", "left_voluntarily_12m"), ("absence", "unplanned_absence_days_6m")):
        if column in frame:
            try:
                risks[outcome] = team_risk(frame, outcome)
            except ValueError:
                pass
    return team_watchlist(team_scorecard(frame, analysis), risks)


# An analysis that ran but found no robust association (assessable, not missing).
NO_FINDINGS = {"findings": pd.DataFrame(columns=["robustness_status", "outcome", "effect", "item"])}

UPLOADS = {
    "survey_only": lambda: make_upload((3,), "none"),
    "multi_wave": lambda: make_upload((4, 7, 9), "full"),
    "partial_outcomes": lambda: make_upload((2, 5), "partial"),
}


@pytest.mark.parametrize("kind", list(UPLOADS))
def test_heatmap_top_25_is_the_page_result_and_fits_model_context(kind):
    frame = UPLOADS[kind]()
    result = execute(ctx_for(frame), "rank_teams", {"basis": "heatmap", "limit": 25})
    page = heatmap_projection(frame, page_watchlist(frame))
    assert result["availability"] == "available"
    assert [r["team_id"] for r in result["rows"]] == page["rows"]["team_id"].head(25).tolist()
    assert result["ranking_basis"] == page["ranking_basis"]
    assert result["wave"] == model_wave(frame)
    view = json.loads(model_view(result))
    assert len(model_view(result)) <= MAX_RESULT_CHARS and "status" not in view
    assert [r["team_id"] for r in view["rows"]] == [r["team_id"] for r in result["rows"][:len(view["rows"])]]


@pytest.mark.parametrize("kind", list(UPLOADS))
def test_watchlist_top_n_matches_page_order_and_states_its_basis(kind):
    frame = UPLOADS[kind]()
    result = execute(ctx_for(frame), "rank_teams", {"basis": "watchlist", "limit": 25})
    page = page_watchlist(frame)
    assert [r["team_id"] for r in result["rows"]] == page["team_id"].head(25).tolist()
    assert [r["rank"] for r in result["rows"]] == list(range(1, 26))
    expected = "urgency_then_q12" if page["urgency"].gt(0).any() else "q12_descriptive"
    assert result["ranking_basis"] == expected
    if expected == "q12_descriptive":
        assert "descriptive" in result["verdict"] and "descriptive" in result["rule"]
    assert all(isinstance(r["q12_average"], float) for r in result["rows"])
    assert result["values"]["needs_attention_teams"] == int(page["needs_attention"].sum())
    # Bounded before model context: the top of the ranking, with the true total.
    view = json.loads(model_view(result))
    assert len(json.dumps(view)) <= MAX_RESULT_CHARS
    assert view["rows"][0]["team_id"] == result["rows"][0]["team_id"]
    if len(view["rows"]) < len(result["rows"]):
        assert view["rows_total"] == 25


@pytest.mark.parametrize("kind", list(UPLOADS))
def test_chart_is_built_from_the_ranking_result_id_in_rule_order(kind):
    frame = UPLOADS[kind]()
    thread = {}
    result = execute(ctx_for(frame), "rank_teams", {"basis": "watchlist", "limit": 10})
    workspace(thread)["results"][result["result_id"]] = result
    artifact = create_artifact(thread, kind="chart", result_id=result["result_id"],
                               chart_type="bar", x="team_id", y="q12_average")
    assert artifact["result_id"] == result["result_id"]
    spec = render_chart(thread, artifact).to_dict()
    assert spec["encoding"]["x"]["sort"] is None          # rule order, not alphabetical
    assert _chart_png(thread, artifact).startswith(b"\x89PNG")


def test_survey_only_outcome_rules_are_unassessable_not_zero_match():
    frame = UPLOADS["survey_only"]()
    for basis in ("priority", "strategy", "productivity"):
        result = execute(ctx_for(frame, analysis=NO_FINDINGS), "rank_teams", {"basis": basis})
        assert result["availability"] == "unassessable", basis
        assert result["rows"] == []


def test_assessable_zero_match_is_distinct_from_unassessable():
    frame = make_upload((6, 8), "full", flat_outcomes=True)
    result = execute(ctx_for(frame, analysis=NO_FINDINGS), "rank_teams", {"basis": "priority"})
    assert result["availability"] == "zero_matches"
    assert result["values"]["total_matches"] == 0
    assert "no matching" in result["verdict"]


def test_named_rules_are_detected_and_descriptive_q12_is_not_a_rule():
    ctx = ctx_for(UPLOADS["survey_only"]())
    assert requested_basis("Choose teams by watchlist urgency and chart their Q12 averages", ctx) == "watchlist"
    assert requested_basis("Chart the first 25 heatmap teams", ctx) == "heatmap"
    assert requested_basis("Show the Priority teams", ctx) == "priority"
    assert requested_basis("Which teams should we start here with on the strategy list?", ctx) == "strategy"
    assert requested_basis("Which teams have the lowest Q12 average?", ctx) is None
    assert requested_basis("Show watchlist teams", ctx_for(UPLOADS["survey_only"](), team="X0001")) is None


def test_watchlist_chart_request_never_falls_back_to_a_generic_q12_result():
    frame = UPLOADS["multi_wave"]()
    ctx, thread = ctx_for(frame), {}
    client = scripted_client(
        model_message(tool_calls=[Call("retrieve", {"operation": "series", "arguments":
                                                    {"measure": "q12_average", "group_by": "team"}})]),
        model_message(content="Here are team Q12 averages."),
        model_message(content="Here are team Q12 averages by team."),
    )
    reply = run_turn(ctx, thread, "Choose teams by watchlist urgency and chart their Q12 averages",
                     client=client)
    assert [r["operation"] for r in reply["results"]] == ["rank_teams"]
    assert reply["results"][0]["arguments"]["basis"] == "watchlist"
    assert reply["artifacts"], "a chart is built from the requested rule"
    artifact = workspace(thread)["artifacts"][reply["artifacts"][0]]
    assert artifact["result_id"] == reply["results"][0]["result_id"]
    assert artifact["spec"]["y"] == "q12_average"
    assert reply["results"][0]["ranking_basis"] in reply["answer"]


def test_model_receives_bounded_top_25_and_charts_from_its_result_id():
    frame = UPLOADS["multi_wave"]()
    ctx, thread = ctx_for(frame), {}
    first = model_message(tool_calls=[Call("retrieve", {"operation": "rank_teams",
                                                        "arguments": {"basis": "watchlist", "limit": 25}})])
    client = scripted_client(first, model_message(content="pending"))
    # Second response depends on the stored result ID; build it lazily.
    responses = []

    def create(**kwargs):
        client.calls.append(kwargs)
        if not responses:
            responses.append(1)
            return SimpleNamespace(choices=[SimpleNamespace(message=first)])
        tool_message = json.loads(kwargs["messages"][-1]["content"])
        if len(responses) == 1:
            responses.append(1)
            assert len(kwargs["messages"][-1]["content"]) <= MAX_RESULT_CHARS
            assert tool_message.get("status") != "too_large"
            rid = tool_message["result_id"]
            return SimpleNamespace(choices=[SimpleNamespace(message=model_message(tool_calls=[Call(
                "make_artifact", {"kind": "chart", "result_id": rid, "chart_type": "bar",
                                  "x": "team_id", "y": "q12_average"})]))])
        return SimpleNamespace(choices=[SimpleNamespace(message=model_message(
            content="The chart shows the watchlist teams in the rule's own order."))])

    client.chat.completions.create = create
    reply = run_turn(ctx, thread, "Chart the Q12 averages of the top 25 watchlist teams", client=client)
    assert reply["mode"] == "ai"
    stored = workspace(thread)["results"][reply["results"][0]["result_id"]]
    assert len(stored["rows"]) == 25                    # full top-N kept for the chart
    artifact = workspace(thread)["artifacts"][reply["artifacts"][0]]
    assert artifact["result_id"] == stored["result_id"]


def test_watchlist_page_filters_match_the_page_view():
    frame = UPLOADS["multi_wave"]()
    page = page_watchlist(frame, NO_FINDINGS)
    department = page["department"].iloc[0]
    shown = page.loc[page["department"].eq(department) & page["needs_attention"]]
    result = execute(ctx_for(frame, analysis=NO_FINDINGS), "rank_teams",
                     {"basis": "watchlist", "limit": 25, "department": department, "attention_only": True})
    if shown.empty:
        assert result["availability"] == "zero_matches"
    else:
        assert [r["team_id"] for r in result["rows"]] == shown["team_id"].head(25).tolist()
        assert all(r["needs_attention"] for r in result["rows"])


def test_attention_only_is_unassessable_for_survey_only_and_zero_match_when_assessed():
    survey = execute(ctx_for(UPLOADS["survey_only"](), analysis=NO_FINDINGS), "rank_teams",
                     {"basis": "watchlist", "attention_only": True})
    assert survey["availability"] == "unassessable" and survey["rows"] == []
    flat = make_upload((6, 8), "full", flat_outcomes=True)
    assessed = execute(ctx_for(flat, analysis=NO_FINDINGS), "rank_teams",
                       {"basis": "watchlist", "attention_only": True})
    if page_watchlist(flat, NO_FINDINGS)["needs_attention"].any():
        assert assessed["availability"] == "available"
    else:
        assert assessed["availability"] == "zero_matches"
