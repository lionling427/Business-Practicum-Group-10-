"""Offline contracts for availability, page data and pinned artifacts."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.auth import HR
from src.tools.agent_dialogue import capture_deck_manifest, conversation_binding, conversation_for, superseded_for
from src.tools.analyst_artifacts import ArtifactError, create_artifact, deck_slides, edit_deck, refresh_manifest, remember_result, revise_artifact
from src.tools.analyst_catalog import AnalystContext, available_catalog, execute, revalidate_result
from src.tools.dashboard import heatmap_projection, kpi_tiles, team_watchlist
from src.tools.financial import Assumptions, current_costs, department_costs
from src.tools.insights import analysis_frame, team_scorecard
from src.tools.longitudinal import explain_team_change, item_change, team_change
from src.tools.strengths import company_profile, demo_strengths, read_strengths, team_profiles
from src.tools.result_contract import RULE_VERSIONS, scenario_comparison_binding
from src.tools.waves import latest_wave, model_wave
from src.tools.visualization import build_overview


UPLOADS = Path(__file__).resolve().parents[2] / "synthetic_data_v2" / "six_wave_demo" / "uploads"


def context(frame, signature="upload", assumptions=None):
    return AnalystContext(frame, None, None,
                          assumptions or Assumptions(headcount=len(analysis_frame(frame))),
                          "hr", HR, signature, signature + ":company")


def test_survey_only_heatmap_is_descriptive_and_outcome_rules_unassessable():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = context(frame)
    overview = execute(ctx, "overview_tiles", {})
    assert overview["rows"] == kpi_tiles(frame)
    strategy = execute(ctx, "rank_teams", {"basis": "strategy"})
    priority = execute(ctx, "rank_teams", {"basis": "priority"})
    assert strategy["availability"] == priority["availability"] == "unassessable"
    assert "no matching" not in strategy["verdict"]
    page_rows = heatmap_projection(frame, team_watchlist(team_scorecard(frame), {}))
    catalog = execute(ctx, "rank_teams", {"basis": "heatmap", "limit": 25})
    assert catalog["ranking_basis"] == page_rows["ranking_basis"] == "q12_descriptive"
    assert catalog["rows"][0]["team_id"] == page_rows["rows"].iloc[0]["team_id"]
    assert catalog["rows"][0]["q12_average"] == pytest.approx(
        page_rows["rows"].iloc[0]["q12_average"])
    assert execute(ctx, "section", {"name": "teams"})["availability"] == "partial"
    assert execute(ctx, "section", {"name": "financials"})["availability"] == "unassessable"
    cost = execute(ctx, "financial_receipt", {"measure": "total_people_cost"})
    departments = execute(ctx, "financial_receipt", {"measure": "department_costs"})
    assert cost["availability"] == departments["availability"] == "unassessable"
    assert cost["values"]["result"] is None
    assert departments["rows"] == []


def test_priority_count_is_unavailable_without_observed_outcomes_even_if_other_analysis_exists():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    findings = pd.DataFrame(columns=["robustness_status", "outcome", "effect", "item"])
    result = execute(replace(context(frame), analysis={"findings": findings}),
                     "rank_teams", {"basis": "priority"})
    assert result["availability"] == "unassessable"
    assert "total_matches" not in result["values"]


def test_strengths_page_aggregates_share_catalog_results_and_source_identity():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    strengths = read_strengths(demo_strengths(frame))
    ctx = replace(context(frame), strengths_data=strengths,
                  strengths_source="file", strengths_signature="supplied-source-a")
    company = execute(ctx, "strengths", {"scope": "company"})
    teams = execute(ctx, "strengths", {"scope": "teams", "limit": 20})
    expected_company = company_profile(strengths)
    expected_teams = team_profiles(strengths, frame, team_scorecard(frame))
    assert company["values"]["people"] == expected_company["people"]
    assert company["values"]["mix"] == pytest.approx(expected_company["mix"].to_dict())
    assert company["rows"] == pytest.approx(expected_company["top_themes"].to_dict())
    assert [row["team_id"] for row in teams["rows"]] == expected_teams["team_id"].head(20).tolist()
    assert teams["values"]["team_count"] == len(expected_teams)
    assert all(row["people_with_strengths"] >= 5 for row in teams["rows"])
    assert company["binding"]["source_identity"] == "supplied-source-a"
    assert not revalidate_result(replace(ctx, strengths_signature="supplied-source-b"), company)
    demo = execute(replace(ctx, strengths_source="demo"), "strengths", {"scope": "company"})
    assert demo["availability"] == "blocked" and demo["rows"] == []


def test_strengths_pilot_is_unassessable_without_two_waves():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = replace(context(frame), strengths_data=read_strengths(demo_strengths(frame)),
                  strengths_source="file", strengths_signature="supplied-source-a")
    pilot = execute(ctx, "strengths_pilot", {"measure": "Q03"})
    assert pilot["availability"] == "unassessable"
    assert pilot["values"]["status"] == "no_pilot"
    assert pilot["binding"]["source_identity"] == "supplied-source-a"


def test_multiwave_financial_page_receipt_and_forecast_share_waves_and_values():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    ctx = context(frame)
    overview = execute(ctx, "overview_tiles", {})
    assert overview["rows"] == kpi_tiles(frame)
    receipt = execute(ctx, "financial_receipt", {"measure": "total_people_cost"})
    departments = execute(ctx, "financial_receipt", {"measure": "department_costs"})
    assert receipt["values"]["all_costs"] == current_costs(frame, ctx.assumptions)
    assert pd.DataFrame(departments["rows"])["total_cost"].sum() == pytest.approx(
        department_costs(frame, ctx.assumptions)["total_cost"].sum())
    assert receipt["wave"] == model_wave(frame)
    forecast = execute(ctx, "forecast", {})
    assert forecast["availability"] == "available"
    assert forecast["wave"] == forecast["values"]["next_wave"]
    assert latest_wave(frame) != model_wave(frame)
    assert forecast["survey_wave"] == latest_wave(frame)
    assert forecast["model_wave"] == model_wave(frame)
    assert revalidate_result(ctx, receipt)
    changed = replace(ctx, assumptions=replace(ctx.assumptions, avg_salary=ctx.assumptions.avg_salary + 1000))
    assert not revalidate_result(changed, receipt)


def test_department_chart_pages_include_every_department_beyond_catalog_page_limit():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    identifiers = sorted(frame["team_id"].dropna().unique())
    departments = {team: f"Division {index % 35:02d}"
                   for index, team in enumerate(identifiers)}
    frame["department"] = frame["team_id"].map(departments)
    ctx = context(frame)
    first = execute(ctx, "financial_receipt", {"measure": "department_costs"})
    second = execute(ctx, "financial_receipt",
                     {"measure": "department_costs", "offset": len(first["rows"])})
    actual = first["rows"] + second["rows"]
    expected = department_costs(frame, ctx.assumptions).to_dict("records")
    assert first["values"]["department_count"] == 35
    assert len(first["rows"]) == 30
    assert len(actual) == 35
    assert [row["department"] for row in actual] == [row["department"] for row in expected]
    assert sum(row["total_cost"] for row in actual) == pytest.approx(
        sum(row["total_cost"] for row in expected))


def test_department_cost_shares_need_a_department_field():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    result = execute(context(frame.drop(columns=["department"])),
                     "financial_receipt", {"measure": "department_costs"})
    assert result["availability"] == "unassessable"
    assert result["rows"] == []


@pytest.mark.parametrize("upload", ["long_main_seed01_wave_01_asof.csv",
                                    "long_main_seed01_wave_05_asof.csv"])
def test_executive_scorecard_page_and_catalog_share_owner_values(upload):
    frame = pd.read_csv(UPLOADS / upload)
    ctx = context(frame)
    team = str(frame["team_id"].iloc[0])
    for scope, identifier in ((None, None), ("department", frame["department"].iloc[0]),
                              ("team_id", team)):
        result = execute(ctx, "overview_scorecard", {"scope": scope, "id": identifier})
        owner = build_overview(frame, scope, identifier)
        assert result["availability"] == "available"
        assert result["values"]["current"] == owner["current"]
        assert result["values"]["pct_engaged"] == owner["pct_engaged"]
        assert result["values"]["delta"] == owner["delta"]
        assert result["rows"] == owner["trend"].to_dict("records")


def test_executive_scorecard_suppresses_a_small_team_cell():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    team = str(frame["team_id"].iloc[0])
    frame = frame.loc[~frame["team_id"].eq(team)].copy()
    sparse = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    frame = pd.concat([frame, sparse.loc[sparse["team_id"].eq(team)].head(4)],
                      ignore_index=True)
    result = execute(context(frame), "overview_scorecard", {"scope": "team_id", "id": team})
    assert result["availability"] == "suppressed"
    assert result["rows"] == []


def test_change_chart_and_catalog_share_the_selected_wave_pair():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    waves = sorted(frame["wave"].dropna().unique())
    args = {"kind": "items", "same_employees": False,
            "before": waves[-2], "after": waves[-1]}
    result = execute(context(frame), "change", args)
    owner = item_change(frame, same_employees=False,
                        before=waves[-2], after=waves[-1])
    assert result["availability"] == "available"
    assert result["values"]["before"] == owner["before"]
    assert result["values"]["after"] == owner["after"]
    assert result["rows"] == owner["table"].to_dict("records")


def test_team_movers_chart_and_story_share_the_catalog_result():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    waves = sorted(frame["wave"].dropna().unique())
    before, after = waves[-2:]
    owner = team_change(frame, before=before, after=after)
    result = execute(context(frame), "change",
                     {"kind": "teams", "before": before, "after": after,
                      "extremes": 8})
    expected = pd.concat([owner.head(8), owner.tail(8)]).drop_duplicates("team_id")
    assert result["ranking_basis"] == "largest_falls_and_rises"
    assert result["values"]["team_count"] == len(owner)
    assert result["values"]["story"] == explain_team_change(owner)
    assert result["rows"] == expected.to_dict("records")


def test_financial_factor_scenario_uses_page_pricing_owners_and_current_assumptions():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = replace(context(frame), analysis={"findings": pd.DataFrame()},
                  traps={"manager": {"affected": []}})
    frame["left_voluntarily_12m"] = float("nan")
    frame.loc[frame.index[0], "left_voluntarily_12m"] = 1
    priced = pd.DataFrame([{"item": "Q04", "label": "Recognition",
                            "yearly_value": 1200.0, "people_below": 6.0,
                            "outcomes": "turnover"}])
    with (patch("src.tools.analyst_catalog.factor_value", return_value=priced) as factors,
          patch("src.tools.analyst_catalog.factor_value_range",
                return_value={"Q04": (900.0, 1500.0)}) as ranges):
        result = execute(ctx, "financial_scenario", {})
    factors.assert_called_once_with(frame, ctx.analysis, ctx.assumptions, ctx.traps)
    ranges.assert_called_once_with(frame, ctx.analysis, ctx.assumptions, ctx.traps)
    assert result["rows"][0]["yearly_value"] == 1200.0
    assert result["values"]["ranges"]["Q04"] == [900.0, 1500.0]
    assert result["ranking_basis"] == "yearly_modeled_value"
    assert result["availability"] == "partial"
    assert not revalidate_result(replace(ctx, assumptions=replace(
        ctx.assumptions, avg_salary=ctx.assumptions.avg_salary + 1000)), result)


def test_financial_factor_result_distinguishes_no_verified_factor_from_zero_value():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = replace(context(frame), analysis={"findings": pd.DataFrame()}, traps={})
    with (patch("src.tools.analyst_catalog.factor_value", return_value=pd.DataFrame()),
          patch("src.tools.analyst_catalog.factor_value_range", return_value={})):
        blocked = execute(ctx, "financial_scenario", {})
    assert blocked["availability"] == "blocked"
    no_value = pd.DataFrame([{"item": "Q04", "yearly_value": 0.0}])
    with (patch("src.tools.analyst_catalog.factor_value", return_value=no_value),
          patch("src.tools.analyst_catalog.factor_value_range", return_value={})):
        assessed = execute(ctx, "financial_scenario", {})
    assert assessed["availability"] == "zero_matches"
    assert "No factor" in assessed["verdict"]


def test_partial_outcomes_and_assessable_zero_match_are_distinct():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    frame["left_voluntarily_12m"] = 0.0
    frame["unplanned_absence_days_6m"] = float("nan")
    partial = execute(context(frame), "financial_receipt", {"measure": "total_people_cost"})
    assert partial["availability"] == "partial"
    assert partial["values"]["result"] == 0
    assert partial["values"]["missing_outcomes"] == ["absence"]
    unrun = execute(context(frame), "rank_teams", {"basis": "priority"})
    assert unrun["availability"] == "unassessable"
    assert unrun["missing"]["required"] == "tested outcome analysis"
    with patch("src.tools.analyst_catalog.build_action_story", return_value={"start_here": pd.DataFrame()}):
        result = execute(replace(context(frame), analysis={"findings": pd.DataFrame()}),
                         "rank_teams", {"basis": "strategy"})
    assert result["availability"] == "zero_matches"
    assert result["rows"] == []
    assert "no matching" in result["verdict"]


def test_missing_observed_values_are_not_advertised_and_small_teams_are_suppressed():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    frame["left_voluntarily_12m"] = float("nan")
    assert "voluntary_turnover" not in available_catalog(context(frame))["measures"]
    small = frame.head(4).copy()
    small["left_voluntarily_12m"] = 0
    result = execute(context(small), "rank_teams", {"basis": "priority"})
    assert result["availability"] == "suppressed"
    assert "no matching" not in result["verdict"]


def test_recommendations_catalog_uses_same_change_evidence_and_plan_rows_as_page():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    frame["performance_rating"] = 3.0
    change = {"results": pd.DataFrame()}
    ctx = replace(context(frame), change=change,
                  analysis={"findings": pd.DataFrame(columns=["robustness_status",
                                                               "outcome", "effect", "item"])})
    levers = pd.DataFrame([{"item": "Q04", "points_per_point": 0.1}])
    plans = pd.DataFrame([{"team_id": "A", "department": "Sales", "people": 8,
                           "performance": 3.0, "start_with": "Q04", "team_score": 2.0,
                           "company_score": 3.0, "estimated_gain": 0.1,
                           "tier": "Biggest opportunity", "evidence": "Good",
                           "source": "Same employees over time"}])
    with (patch("src.tools.analyst_catalog.productivity_levers", return_value=levers) as lever_owner,
          patch("src.tools.analyst_catalog.team_plans", return_value=plans)):
        shared = execute(ctx, "recommendation_levers", {})
        result = execute(ctx, "rank_teams", {"basis": "productivity"})
    assert shared["rows"][0]["item"] == "Q04"
    assert lever_owner.call_count == 2
    lever_owner.assert_called_with(frame, ctx.analysis, change)
    assert result["rows"][0]["start_with"] == plans.iloc[0]["start_with"]
    assert result["rows"][0]["estimated_gain"] == plans.iloc[0]["estimated_gain"]
    assert result["ranking_basis"] == "estimated_performance_gain"


def test_group_risk_quality_and_survey_model_waves_are_not_conflated():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_05_asof.csv")
    ctx = context(frame)
    for status, expected in (("useful", "available"), ("rejected", "blocked")):
        model = {"status": status, "status_text": "Model check result",
                 "table": pd.DataFrame([{"department": "Sales", "employees": 12,
                                         "high_risk_share": 0.2}])}
        with patch("src.tools.analyst_catalog.employee_risk_by_group", return_value=model):
            result = execute(ctx, "group_risk", {"group": "department"})
        assert result["availability"] == expected
        assert result["quality"] == status
        assert result["wave"] == {"survey": latest_wave(frame), "model": model_wave(frame)}
        assert result["survey_wave"] != result["model_wave"]
        assert bool(result["rows"]) == (status == "useful")


def test_trust_health_summary_uses_the_existing_report_and_block_status():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    report = {"summary": {"checks_run": 2, "pass": 1, "warn": 0, "fail": 1,
                          "blocked_outcomes": ["absence"]},
              "checks": [{"step": "1", "check": "Check A", "status": "PASS", "detail": "ok"},
                         {"step": "2", "check": "Check B", "status": "FAIL", "detail": "missing"}]}
    ctx = replace(context(frame), health_report=report)
    result = execute(ctx, "data_health", {})
    assert result["values"]["summary"] == report["summary"]
    assert result["availability"] == "partial"
    assert result["rows"][1]["status"] == "FAIL"
    assert not revalidate_result(replace(ctx, upload_signature="changed"), result)
    report["summary"]["blocked_outcomes"] = ["all"]
    assert execute(ctx, "data_health", {})["availability"] == "blocked"


def test_completed_audit_verdict_is_shared_and_old_audit_is_not_reused():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    audit = {"verdict": ("warn", "Review before sharing", "One check needs context"),
             "counts": {"pass": 2, "warn": 1, "fail": 0, "skip": 0},
             "checks": [{"area": "quality", "check": "Repeatability", "status": "warn"}]}
    ctx = replace(context(frame), audit_result=audit)
    result = execute(ctx, "audit_summary", {})
    assert result["values"]["audit_verdict"] == list(audit["verdict"])
    assert result["availability"] == "partial"
    assert result["rows"][0]["status"] == "warn"
    assert not revalidate_result(replace(ctx, audit_result=None), result)
    assert execute(replace(ctx, audit_result=None), "audit_summary", {})["availability"] == "unassessable"


def test_trust_analytical_check_cards_use_current_owner_states():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    traps = {"wave": "wave 1"}
    for name in ("department", "manager", "nonresponse"):
        traps[name] = {"status": "clear", "headline": f"{name} checked",
                       "points": ["No reported conflict"], "table": pd.DataFrame()}
    traps["manager"]["status"] = "cannot_test"
    ctx = replace(context(frame), traps=traps)
    result = execute(ctx, "analytical_traps", {})
    assert result["availability"] == "partial"
    assert result["rows"][1]["status"] == traps["manager"]["status"]
    assert result["values"]["survey"] == traps["wave"]
    assert not revalidate_result(replace(ctx, upload_signature="other"), result)


def test_small_team_item_cell_is_suppressed_in_shared_heatmap():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    team = frame["team_id"].iloc[0]
    indices = frame.index[frame["team_id"].eq(team)]
    frame.loc[indices[4:], "Q04"] = float("nan")
    projection = heatmap_projection(frame, team_watchlist(team_scorecard(frame), {}))
    row = projection["rows"].loc[lambda d: d["team_id"].eq(team)].iloc[0]
    assert pd.isna(row["Q04"])
    assert projection["suppressed_item_cells"] > 0


def test_chart_revision_is_pinned_and_stale_result_blocks_deck():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = context(frame)
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    thread = {}
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            x="wave", y="value", chart_type="bar")
    edit_deck(thread, action="new")
    deck = edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    pinned = deck["slides"][0]["version_id"]
    revise_artifact(thread, chart["artifact_id"], chart_type="line")
    assert deck["slides"][0]["version_id"] == pinned
    assert chart["versions"][pinned]["spec"]["chart_type"] == "bar"
    edit_deck(thread, action="update_slide", index=1)
    assert deck["slides"][0]["version_id"] == chart["version_id"]
    assert len(deck_slides(thread, ctx=ctx)) == 2
    with pytest.raises(ArtifactError, match="stale or inaccessible"):
        deck_slides(thread, ctx=replace(ctx, upload_signature="different"))
    old_version = RULE_VERSIONS["series"]
    try:
        RULE_VERSIONS["series"] = old_version + 1
        with pytest.raises(ArtifactError, match="stale or inaccessible"):
            deck_slides(thread, ctx=ctx)
    finally:
        RULE_VERSIONS["series"] = old_version


def test_changed_assumptions_archive_chat_without_reusing_it_as_evidence():
    state = {"user_id": "hr", "role": HR, "scope_signature": "company",
             "upload_signature": "upload", "upload_identity": "content"}
    old = conversation_binding(state, assumptions_signature="salary-a")
    conversation_for(state, old)["messages"].append({"role": "assistant", "content": "Old amount"})
    new = conversation_binding(state, assumptions_signature="salary-b")
    assert conversation_for(state, new)["messages"] == []
    assert superseded_for(state, new)[0]["messages"][0]["content"] == "Old amount"
    state["upload_signature"] = "new upload"
    newer = conversation_binding(state, assumptions_signature="salary-b")
    assert conversation_for(state, newer)["messages"] == []
    assert superseded_for(state, newer) == []


def test_saved_scenario_comparison_binding_changes_with_inputs_and_rule():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = context(frame)
    bound = scenario_comparison_binding(ctx, model_wave(frame))
    assert bound == scenario_comparison_binding(ctx, model_wave(frame))
    assert bound != scenario_comparison_binding(replace(
        ctx, assumptions=replace(ctx.assumptions, avg_salary=70000)), model_wave(frame))
    assert bound != scenario_comparison_binding(replace(ctx, upload_signature="other"), model_wave(frame))
    assert bound != scenario_comparison_binding(replace(ctx, scope_signature="other"), model_wave(frame))
    assert bound != scenario_comparison_binding(ctx, "another wave")
    old_version = RULE_VERSIONS["scenario"]
    try:
        RULE_VERSIONS["scenario"] = old_version + 1
        assert bound != scenario_comparison_binding(ctx, model_wave(frame))
    finally:
        RULE_VERSIONS["scenario"] = old_version


def test_upload_manifest_has_no_old_values_and_requires_fresh_authorized_result():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    ctx = context(frame)
    state = {"user_id": "hr", "role": HR, "scope_signature": ctx.scope_signature,
             "upload_signature": ctx.upload_signature, "upload_identity": "content"}
    thread = conversation_for(state, conversation_binding(state))
    result = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    remember_result(thread, result)
    chart = create_artifact(thread, kind="chart", result_id=result["result_id"],
                            x="wave", y="value", title="Old upload: 9,999 people")
    edit_deck(thread, action="new", name="Old upload: 9,999 people")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"],
              title="Old upload: 9,999 people")
    capture_deck_manifest(state)
    manifest = state["ask_ai_deck_manifest"][0]
    assert "rows" not in repr(manifest) and "values" not in repr(manifest)
    assert "9,999" not in repr(manifest)
    new_ctx = replace(ctx, upload_signature="new-upload", scope_signature="new-upload:company")
    restored = {}
    refresh_manifest(restored, new_ctx, manifest)
    assert len(deck_slides(restored, ctx=new_ctx)) == 2
    with pytest.raises(ArtifactError, match="inaccessible"):
        refresh_manifest({}, replace(new_ctx, user_id="another-user"), manifest)


def test_changed_cost_assumption_marks_old_deck_stale_until_explicit_refresh():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    frame.loc[frame.index[0], "left_voluntarily_12m"] = 1
    ctx = context(frame)
    state = {"user_id": "hr", "role": HR, "scope_signature": ctx.scope_signature,
             "upload_signature": ctx.upload_signature, "upload_identity": "content"}
    before_binding = conversation_binding(state, assumptions_signature="before")
    thread = conversation_for(state, before_binding)
    receipt = execute(ctx, "financial_receipt", {"measure": "department_costs"})
    remember_result(thread, receipt)
    chart = create_artifact(thread, kind="chart", result_id=receipt["result_id"],
                            x="department", y="total_cost")
    edit_deck(thread, action="new")
    edit_deck(thread, action="add", artifact_id=chart["artifact_id"])
    changed = replace(ctx, assumptions=replace(ctx.assumptions,
                                               avg_salary=ctx.assumptions.avg_salary + 1000))
    assert not revalidate_result(changed, receipt)
    after = conversation_for(state, conversation_binding(state, assumptions_signature="after"))
    assert after["messages"] == []
    assert state["ask_ai_deck_manifest"]
    refresh_manifest(after, changed, state["ask_ai_deck_manifest"][0])
    assert len(deck_slides(after, ctx=changed)) == 2
    assert receipt["result_id"] not in after["workbench"]["results"]
