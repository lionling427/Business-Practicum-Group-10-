"""Role-checked, bounded analytical operations used by Ask AI."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.auth import CEO_CFO, HR, MANAGER, authorized_teams
from src.tools.action_story import MAX_START_TEAMS, build_action_story
from src.tools.dashboard import heatmap_projection, kpi_tiles, latest_responses, team_watchlist, wave_summary
from src.tools.financial import Assumptions, current_costs, department_costs, engagement_value
from src.tools.insights import ITEM_LABELS, MIN_TEAM_SIZE, PRIORITY_SHARE, Q12_ITEMS, WORKDAYS_PER_YEAR, analysis_frame, dollar_impact, manager_brief, team_scorecard
from src.tools.longitudinal import INDEX, explain_team_change, item_change, survey_waves, team_change
from src.tools.manager_basis import team_goal_brief
from src.tools.prediction import employee_risk_by_group, forecast_engagement, team_risk
from src.tools.priorities import factor_value, factor_value_range
from src.tools.recommendations import productivity_levers, team_plans
from src.tools.scenario import contributions, simulate
from src.tools.strengths import company_profile, pilot_effect, team_profiles
from src.tools.traps import TRAP_NAMES, trap_summary
from src.tools.result_contract import binding_for, is_current, result_id, rule_for, verdict
from src.tools.team_followups import build_team_record
from src.tools.traps import run_trap_checks
from src.tools.waves import latest_wave, model_wave
from src.tools.visualization import SCOPE_COLUMNS, _respondents, build_overview, item_results


class EvidenceUnavailable(ValueError):
    """An authorized result cannot be reported from the current data."""


@dataclass(frozen=True)
class AnalystContext:
    df: pd.DataFrame
    analysis: dict | None
    change: dict | None
    assumptions: Assumptions
    user_id: str
    role: str
    upload_signature: str
    scope_signature: str
    manager_id: str | None = None
    selected_team: str | None = None
    health_report: dict | None = None
    traps: dict | None = None
    strengths_data: dict | None = None
    strengths_source: str | None = None
    strengths_signature: str | None = None
    audit_result: dict | None = None


MEASURES = {
    "q12_average": ("Q12 points", "q12_average", "Overview"),
    "engaged_share": ("percent", "pct_engaged", "Overview"),
    "voluntary_turnover": ("percent", "turnover", "Outcomes"),
    "unplanned_absence": ("days per six months", "absence", "Outcomes"),
    "performance_rating": ("rating points", "performance", "Outcomes"),
}
MEASURE_COLUMNS = {
    "voluntary_turnover": "left_voluntarily_12m",
    "unplanned_absence": "unplanned_absence_days_6m",
    "performance_rating": "performance_rating",
}
OPERATIONS = {
    "metrics": "Reportable survey and observed outcome measures by wave and authorized group",
    "overview_tiles": "Current Executive summary headline tiles and prior-wave comparisons",
    "overview_scorecard": "Current company, department or team Executive summary scorecard",
    "series": "Reportable measure grouped by survey wave, department or team for a table or chart",
    "q12_items": "All reportable Q12 item scores, ranked by company gap or absolute score",
    "team_evidence": "Team drill-down Priority, observed comparisons, and separate modeled risk",
    "rank_teams": "Existing named Strategy, Priority, watchlist, or Recommendations team lists",
    "financial_receipt": "Current cost or modeled value with formula, inputs and assumptions",
    "financial_scenario": "Verified factor values and uncertainty ranges using current Financial Impact assumptions",
    "scenario": "Existing bounded scenario simulation with current lifts, population and assumptions",
    "coach_basis": "The team's Manager Coach focus and project-written practices",
    "recommendation_levers": "Verified performance levers used by Recommendations",
    "findings": "Tested statistical findings and their model quality",
    "change": "Existing wave-to-wave item or reportable team change calculation",
    "forecast": "Existing backtested next-wave Q12 forecast, when sufficient waves exist",
    "group_risk": "Existing group turnover model, held-out quality and fairness status",
    "strengths": "Reportable strengths aggregates from an explicitly supplied source only",
    "strengths_pilot": "Existing coached-versus-comparison team change from an explicitly supplied Strengths source",
    "data_health": "Current upload data-health checks and blocked outcome status",
    "audit_summary": "Current completed statistical audit verdict and check counts",
    "analytical_traps": "Existing department, manager and nonresponse checks for this model wave",
    "methodology": "Documented app rule for engagement, Priority, forecasting or financial estimates",
    "section": "Existing verified Overview, Trends, Teams, Predictions, Recommendations, Trust or Financials summary",
}

# Discoverable page results are references to existing calculation owners, not
# a second set of calculations. The catalog still checks every request at use.
PAGE_RESULTS = (
    ("Overview", "Headline tiles", "overview_tiles", {}),
    ("Overview", "Company, department or team scorecard", "overview_scorecard", {}),
    ("Overview", "Reportable Q12 and engagement measures", "metrics", {}),
    ("Overview", "Survey history", "series", {"measure": "q12_average", "group_by": "wave"}),
    ("Strategy", "Where to start", "rank_teams", {"basis": "strategy"}),
    ("Strategy", "Tested outcome findings", "findings", {}),
    ("Strategy", "Verified performance levers", "recommendation_levers", {}),
    ("Financial Impact", "Department costs", "financial_receipt", {"measure": "department_costs"}),
    ("Financial Impact", "Cost and modeled value receipt", "financial_receipt", {}),
    ("Financial Impact", "Factor value and uncertainty", "financial_scenario", {}),
    ("Financial Impact", "What-if scenario", "scenario", {}),
    ("Team drill-down", "Watchlist", "rank_teams", {"basis": "watchlist"}),
    ("Team drill-down", "Q12 heatmap", "rank_teams", {"basis": "heatmap"}),
    ("Team drill-down", "Priority teams", "rank_teams", {"basis": "priority"}),
    ("Team drill-down", "Selected team flags and comparisons", "team_evidence", {}),
    ("Team drill-down", "Teams that moved", "change", {}),
    ("Team drill-down", "Strengths profile", "strengths", {}),
    ("Team drill-down", "Strengths pilot comparison", "strengths_pilot", {}),
    ("Recommendations", "Performance opportunities", "rank_teams", {"basis": "productivity"}),
    ("Predictions & Risk", "Group risk", "group_risk", {}),
    ("Predictions & Risk", "Next-wave forecast", "forecast", {}),
    ("Predictions & Risk", "Wave comparison", "change", {}),
    ("Trust", "Upload data quality", "data_health", {}),
    ("Trust", "Statistical audit", "audit_summary", {}),
    ("Trust", "Analytical checks", "analytical_traps", {}),
    ("Trust", "Calculation methods", "methodology", {}),
    ("Act", "Reportable Q12 items", "q12_items", {}),
    ("Act", "Manager Coach practice basis", "coach_basis", {}),
)

_INDIVIDUAL_KEYS = frozenset({"employee_id", "person_id", "respondent_id",
                              "employee_record", "raw_response"})


def _reject_individual_records(value):
    """Fail closed if an owner accidentally sends employee-level fields to AI."""
    if isinstance(value, dict):
        if any(str(key).casefold() in _INDIVIDUAL_KEYS for key in value):
            raise EvidenceUnavailable("Individual records are outside Ask AI access.")
        for item in value.values():
            _reject_individual_records(item)
    elif isinstance(value, list):
        for item in value:
            _reject_individual_records(item)


def _jsonable(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.to_dict("records"))
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return _jsonable(value.item())
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _result(ctx, operation, args, *, measure, unit, wave=None, n=None, rows=None,
            values=None, rule, source, quality="reportable", missing=None,
            assumptions=None, caveat="", evidence_type="observed measure",
            availability="available", ranking_basis=None, decision_cap=None,
            display_limit=None, model_state=None, chart=None):
    definition = rule_for(operation, args)
    if availability == "available" and missing:
        availability = "partial"
    binding = binding_for(ctx, definition, wave=_jsonable(wave),
                          assumptions=_jsonable(assumptions or {}),
                          model_state=_jsonable(model_state or quality),
                          reportability=n,
                          source_identity=ctx.strengths_signature
                          if operation in {"strengths", "strengths_pilot"} else None)
    result = {"operation": operation, "arguments": args, "measure": measure,
              "unit": unit, "wave": _jsonable(wave), "respondents": n,
              "survey_wave": _jsonable(latest_wave(ctx.df)),
              "model_wave": _jsonable(model_wave(ctx.df)),
              "missing": _jsonable(missing),
              "rows": _jsonable(rows if rows is not None else []),
              "values": _jsonable(values if values is not None else {}),
              "rule": rule, "quality": quality,
              "assumptions": _jsonable(assumptions or {}), "caveat": caveat,
              "source": source, "evidence_type": evidence_type, "role": ctx.role,
              "selected_team": ctx.selected_team,
              "availability": availability, "ranking_basis": ranking_basis,
              "decision_cap": decision_cap, "display_limit": display_limit,
              "chart": _jsonable(chart),
              "rule_id": definition.rule_id, "rule_version": definition.version,
              "binding": binding, "verdict": verdict(availability, ranking_basis=ranking_basis,
                                                      rule_id=definition.rule_id),
              "claim_ids": [f"{definition.rule_id}:{availability}"]}
    initial_row_count = len(result["rows"])
    _reject_individual_records(result["rows"])
    _reject_individual_records(result["values"])
    if "total_rows" in result["values"]:
        result["pagination"] = {"offset": max(0, int(args.get("offset", 0))),
                                "total_rows": result["values"]["total_rows"],
                                "returned_rows": len(result["rows"]), "next_offset": None}
    while True:
        if "pagination" in result:
            page = result["pagination"]
            page["returned_rows"] = len(result["rows"])
            following = page["offset"] + page["returned_rows"]
            page["next_offset"] = following if following < page["total_rows"] else None
        if len(json.dumps(result, default=str)) <= 9000 or not result["rows"]:
            break
        if "pagination" not in result:
            raise EvidenceUnavailable("This result needs a narrower scope or fewer fields.")
        result["rows"].pop()
    if len(json.dumps(result, default=str)) > 9000 or (initial_row_count and not result["rows"]):
        raise EvidenceUnavailable("This result needs a narrower scope or fewer fields.")
    result["result_id"] = result_id(binding, operation, args, result)
    return result


def _manager_reportable_rows(data, measure=None):
    """Use only independently reportable team/wave cells in an all-teams view."""
    if data.empty or "team_id" not in data:
        return data.iloc[0:0]
    columns = ["team_id", "wave"] if "wave" in data else ["team_id"]
    counts = data.groupby(columns, dropna=True)["team_id"].transform("size")
    allowed = counts.ge(MIN_TEAM_SIZE)
    outcome = MEASURE_COLUMNS.get(measure)
    if outcome:
        if outcome not in data:
            return data.iloc[0:0]
        observed = pd.to_numeric(data[outcome], errors="coerce").notna()
        observed_counts = observed.groupby([data[column] for column in columns],
                                           dropna=True).transform("sum")
        allowed &= observed_counts.ge(MIN_TEAM_SIZE)
    return data.loc[allowed]


def _wave_frame(ctx, wave=None):
    data = _respondents(ctx.df)
    if data.empty:
        raise EvidenceUnavailable("No reportable data is available in this scope.")
    if "wave" not in data:
        if wave not in (None, "latest", 1, "1"):
            raise EvidenceUnavailable("That wave is not in this upload.")
        return data, None
    available = data["wave"].dropna().unique()
    chosen = latest_wave(data) if wave in (None, "latest") else next(
        (v for v in available if str(v) == str(wave)), None)
    if chosen is None:
        raise EvidenceUnavailable("That wave is not in this authorized upload.")
    return data.loc[data["wave"].eq(chosen)], chosen


def _group(ctx, data, scope, identifier, measure=None):
    if scope == "authorized_teams" and ctx.role == MANAGER and not ctx.selected_team:
        group = _manager_reportable_rows(data, measure)
        if len(group) < MIN_TEAM_SIZE:
            raise EvidenceUnavailable(f"Each Manager team and wave needs {MIN_TEAM_SIZE} respondents.")
        return group
    if scope == "company":
        if ctx.role == MANAGER:
            raise EvidenceUnavailable("Company results are outside this conversation's scope.")
        return data
    if scope not in {"team", "department"} or not identifier:
        raise EvidenceUnavailable("Select an authorized team or department.")
    if scope == "department" and (ctx.role == MANAGER or ctx.selected_team):
        raise EvidenceUnavailable("Department results are outside this conversation's scope.")
    if scope == "team":
        identifier = str(identifier).strip().upper()
        if ctx.selected_team and identifier != ctx.selected_team:
            raise EvidenceUnavailable("This conversation is bound to its selected team.")
        if ctx.role == MANAGER and identifier not in authorized_teams(ctx.df, ctx.manager_id or ""):
            raise EvidenceUnavailable("That team is outside this account's scope.")
        if "team_id" not in data:
            raise EvidenceUnavailable("This upload has no team identifiers.")
        selected = data.loc[data["team_id"].astype("string").str.upper().eq(identifier)]
        if len(selected) < MIN_TEAM_SIZE:
            raise EvidenceUnavailable(f"Team details require {MIN_TEAM_SIZE} respondents in this wave.")
        return selected
    if "department" not in data:
        raise EvidenceUnavailable("This upload has no departments.")
    selected = data.loc[data["department"].astype("string").str.casefold().eq(str(identifier).casefold())]
    if selected.empty:
        raise EvidenceUnavailable("That department is absent in this wave.")
    return selected


def available_catalog(ctx):
    columns = set(ctx.df.columns)
    outcome_columns = {"voluntary_turnover": "left_voluntarily_12m",
                       "unplanned_absence": "unplanned_absence_days_6m",
                       "performance_rating": "performance_rating"}
    model_data = analysis_frame(ctx.df)
    measures = [m for m in MEASURES if m not in outcome_columns or (
        outcome_columns[m] in model_data and
        pd.to_numeric(model_data[outcome_columns[m]], errors="coerce").notna().any())]
    operations = dict(OPERATIONS)
    unavailable_operations = {}
    if ctx.strengths_data is None:
        for name in ("strengths", "strengths_pilot"):
            operations.pop(name, None)
            unavailable_operations[name] = "No authorized strengths source is supplied."
    if ctx.analysis is None:
        for name in ("findings", "recommendation_levers"):
            operations.pop(name, None)
            unavailable_operations[name] = "No current tested outcome analysis is available."
    try:
        forecast_status = forecast_engagement(
            ctx.df, "team_id" if ctx.selected_team else None, ctx.selected_team)
    except (KeyError, TypeError, ValueError):
        forecast_status = {"available": False}
    if not forecast_status.get("available"):
        operations.pop("forecast", None)
        unavailable_operations["forecast"] = "A reportable forecast is unavailable for this scope."
    if ctx.role == MANAGER or ctx.selected_team:
        for name in ("overview_tiles", "overview_scorecard", "financial_receipt",
                     "financial_scenario", "scenario", "recommendation_levers",
                     "findings", "group_risk", "data_health", "audit_summary",
                     "analytical_traps", "strengths_pilot", "rank_teams", "section"):
            operations.pop(name, None)
    if ctx.role == MANAGER:
        operations.pop("team_evidence", None)
        operations.pop("strengths", None)
        operations["methodology"] = "Engagement and forecast methods available to this Manager scope"
        operations["q12_items"] = "Reportable Q12 scores in authorized teams, ranked by score or authorized-scope gap"
        operations["series"] = "Reportable measures for authorized teams and waves; no company comparison"
    visible = []
    for page, title, name, args in PAGE_RESULTS:
        if name not in operations or (ctx.role == MANAGER and page not in {
                "Overview", "Act", "Predictions & Risk", "Trust"}):
            continue
        if page == "Act" and ctx.role != MANAGER:
            page = "Overview" if name == "q12_items" else "Team drill-down"
        if page == "Predictions & Risk" and ctx.role == MANAGER:
            page = "Predictions"
        arguments = dict(args)
        if ctx.role == MANAGER and not ctx.selected_team and name in {"metrics", "q12_items"}:
            arguments["scope"] = "authorized_teams"
        if name in {"team_evidence", "coach_basis"} and ctx.selected_team:
            arguments["team_id"] = ctx.selected_team
        visible.append({"page": page, "result": title, "operation": name,
                        "arguments": arguments,
                        "requires": ["team_id"] if name in {"team_evidence", "coach_basis"}
                        and not ctx.selected_team else []})
    return {"operations": operations, "page_results": visible,
            "unavailable_operations": unavailable_operations,
            "measures": measures,
            "waves": [_jsonable(v) for v in ctx.df["wave"].dropna().unique()] if "wave" in columns else [],
            "scope": ("selected Manager team or all my reportable teams; no company comparison" if ctx.role == MANAGER else
                      "selected reportable team and company comparison" if ctx.selected_team else
                      "company, department, reportable teams"),
            "selected_team": ctx.selected_team,
            "limit": f"No individual results; team and team-item cells require {MIN_TEAM_SIZE} nonmissing respondents."}


def execute(ctx: AnalystContext, operation: str, args: dict) -> dict:
    """Validate identity and access at every operation boundary."""
    if ctx.role not in {CEO_CFO, HR, MANAGER} or not ctx.user_id or not ctx.upload_signature:
        raise EvidenceUnavailable("Sign in and upload data before requesting results.")
    if ctx.role == MANAGER:
        if not ctx.manager_id or "team_id" not in ctx.df:
            raise EvidenceUnavailable("No authorized teams are available for this Manager ID.")
        authorized = set(authorized_teams(ctx.df, ctx.manager_id))
        present = set(ctx.df["team_id"].dropna().astype(str).str.strip().str.upper())
        if not present or not present.issubset(authorized):
            raise EvidenceUnavailable("The requested data is outside this account's team scope.")
    if operation not in OPERATIONS or not isinstance(args, dict):
        raise EvidenceUnavailable("That analytical operation is unavailable.")
    _reject_individual_records(args)
    if operation == "data_health":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Upload-wide data health is outside this conversation's scope.")
        report = ctx.health_report
        if not report:
            return _result(ctx, operation, args, measure="upload data health", unit="checks",
                           wave=latest_wave(ctx.df), rule="Existing health_check.check_upload",
                           source="Trust", availability="unassessable",
                           missing={"required": "current upload health checks"},
                           evidence_type="data quality")
        summary = report["summary"]
        blocked = summary.get("blocked_outcomes") or []
        rows = [{key: check.get(key) for key in ("step", "check", "status", "detail")}
                for check in report.get("checks", [])[:25]]
        return _result(ctx, operation, args, measure="upload data health", unit="checks",
                       wave=latest_wave(ctx.df), rows=rows,
                       values={"summary": summary, "checks_shown": len(rows),
                               "checks_total": len(report.get("checks", []))},
                       rule="Existing health_check.check_upload",
                       source="Trust", evidence_type="data quality",
                       availability=("blocked" if "all" in blocked else
                                     "partial" if blocked else "available"),
                       missing={"blocked_outcomes": blocked} if blocked else None,
                       caveat="A passed health check does not prove every analytical conclusion.")
    if operation == "audit_summary":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Upload-wide statistical audit is outside this conversation's scope.")
        audit = ctx.audit_result
        if not audit:
            return _result(ctx, operation, args, measure="statistical audit",
                           unit="checks", wave=model_wave(ctx.df),
                           rule="Existing audit.run_audit", source="Trust",
                           availability="unassessable",
                           missing={"required": "a completed current-upload audit"},
                           evidence_type="independent audit")
        status, summary, detail = audit["verdict"]
        return _result(ctx, operation, args, measure="statistical audit",
                       unit="checks", wave=model_wave(ctx.df),
                       rows=[{"area": c["area"], "check": c["check"],
                              "status": c["status"]} for c in audit["checks"][:25]],
                       values={"audit_verdict": [status, summary, detail],
                               "counts": audit["counts"],
                               "checks_total": len(audit["checks"])},
                       rule="Existing audit.run_audit", source="Trust",
                       quality=status, availability="blocked" if status == "fail" else
                                    "partial" if status == "warn" else "available",
                       evidence_type="independent audit",
                       caveat="The audit checks this run; it does not establish causation.")
    if operation == "analytical_traps":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Upload-wide analytical checks are outside this conversation's scope.")
        traps = ctx.traps if ctx.traps is not None else run_trap_checks(
            ctx.df, ctx.analysis.get("findings") if ctx.analysis else None)
        rows = [{"name": name, "status": traps[name]["status"],
                 "headline": traps[name]["headline"],
                 "points": traps[name]["points"]} for name in TRAP_NAMES]
        missing = [name for name in TRAP_NAMES if traps[name]["status"] == "cannot_test"]
        return _result(ctx, operation, args, measure="analytical trap checks",
                       unit="check status", wave=model_wave(ctx.df), rows=rows,
                       values={"survey": traps["wave"], "summary": trap_summary(traps)},
                       rule="Existing traps.run_trap_checks", source="Trust",
                       availability="partial" if missing else "available",
                       missing={"cannot_test": missing} if missing else None,
                       evidence_type="model quality check",
                       caveat="A clear check does not prove a causal effect.")
    if operation == "overview_tiles":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Company summary tiles are outside this conversation's scope.")
        table = wave_summary(ctx.df)
        prior = table.iloc[-2]["wave"] if len(table) >= 2 else None
        return _result(ctx, operation, args, measure="Executive summary tiles",
                       unit="displayed metric", wave=latest_wave(ctx.df),
                       n=latest_responses(ctx.df), rows=kpi_tiles(ctx.df),
                       values={"previous_wave": prior},
                       rule="Existing dashboard.kpi_tiles and wave_summary",
                       source="Overview", evidence_type="descriptive survey summary",
                       caveat="Changes are descriptive percentage points or Q12 points, not causal effects.")
    if operation == "overview_scorecard":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Company scorecards are outside this conversation's scope.")
        scope = args.get("scope")
        identifier = args.get("id")
        if scope not in (None, *SCOPE_COLUMNS) or (scope is not None and
                (scope not in ctx.df or identifier is None or
                 not ctx.df[scope].astype(str).eq(str(identifier)).any())):
            raise EvidenceUnavailable("Choose a department or team in this upload.")
        try:
            card = build_overview(ctx.df, scope, identifier)
        except ValueError as exc:
            return _result(ctx, operation, args, measure="Executive summary scorecard",
                           unit="Q12 points", wave=latest_wave(ctx.df),
                           values={"reason": str(exc)},
                           rule="Existing visualization.build_overview",
                           source="Overview", availability="suppressed",
                           missing={"required": "reportable scorecard cell"},
                           evidence_type="descriptive survey summary")
        return _result(ctx, operation, args, measure="Executive summary scorecard",
                       unit="Q12 points", wave=card["current_period"],
                       n=card["employees"], rows=card["trend"], values=card,
                       rule="Existing visualization.build_overview",
                       source="Overview", evidence_type="descriptive survey summary",
                       ranking_basis="within_organization_percentile" if scope else None,
                       caveat="Descriptive scorecard and peer percentile, not a causal effect or external benchmark.")
    if operation == "recommendation_levers":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Company recommendations are outside this conversation's scope.")
        modeled = analysis_frame(ctx.df)
        if (ctx.analysis is None or "performance_rating" not in modeled or
                not pd.to_numeric(modeled["performance_rating"], errors="coerce").notna().any()):
            return _result(ctx, operation, args, measure="verified performance levers",
                           unit="rating points per Q12 point", wave=model_wave(ctx.df),
                           rule="Existing recommendations.productivity_levers",
                           source="Recommendations", availability="unassessable",
                           missing={"required": "observed performance and tested analysis"},
                           evidence_type="tested association")
        levers = productivity_levers(ctx.df, ctx.analysis, ctx.change)
        return _result(ctx, operation, args, measure="verified performance levers",
                       unit="rating points per Q12 point", wave=model_wave(ctx.df),
                       rows=levers.head(12),
                       rule="Existing recommendations.productivity_levers",
                       source="Recommendations",
                       availability="available" if not levers.empty else "blocked",
                       quality="verified" if not levers.empty else "no_verified_performance_lever",
                       missing={"required": "verified performance association"} if levers.empty else None,
                       evidence_type="tested association",
                       caveat="Association with performance, not a proven effect of an action.")
    if operation == "metrics":
        measure = str(args.get("measure", "q12_average"))
        if measure not in MEASURES:
            raise EvidenceUnavailable("That measure is unavailable.")
        scope = str(args.get("scope", "team" if ctx.selected_team else "company"))
        identifier = args.get("id") or (ctx.selected_team if scope == "team" else None)
        data, wave = _wave_frame(ctx, args.get("wave"))
        group = _group(ctx, data, scope, identifier, measure)
        if len(group) < MIN_TEAM_SIZE:
            raise EvidenceUnavailable(f"This reporting cell needs at least {MIN_TEAM_SIZE} respondents.")
        outcome = MEASURE_COLUMNS.get(measure)
        if scope != "company" and outcome and (
                outcome not in group or
                pd.to_numeric(group[outcome], errors="coerce").notna().sum() < MIN_TEAM_SIZE):
            raise EvidenceUnavailable(f"This reporting cell needs at least {MIN_TEAM_SIZE} observed outcomes.")
        if scope in {"company", "authorized_teams"}:
            table = wave_summary(group)
            column = MEASURES[measure][1]
            value = table.iloc[-1][column] if column in table else None
        elif scope == "team":
            if measure == "engaged_share":
                from src.tools.visualization import add_engagement_status
                value = add_engagement_status(group)["engaged"].mean() * 100
            else:
                card = team_scorecard(data, ctx.analysis)
                row = card.loc[card["team_id"].astype(str).str.upper().eq(str(identifier).upper())]
                column = MEASURES[measure][1]
                value = row.iloc[0][column] if not row.empty and column in row else None
                if measure == "voluntary_turnover" and value is not None:
                    value *= 100
        else:
            from src.tools.visualization import add_engagement_status
            framed = add_engagement_status(group)
            column = {"q12_average": "q12_mean", "engaged_share": "engaged",
                      "voluntary_turnover": "left_voluntarily_12m",
                      "unplanned_absence": "unplanned_absence_days_6m",
                      "performance_rating": "performance_rating"}[measure]
            value = pd.to_numeric(framed[column], errors="coerce").mean() if column in framed else None
            if measure in {"engaged_share", "voluntary_turnover"} and value is not None:
                value *= 100
        if value is None or not math.isfinite(float(value)):
            raise EvidenceUnavailable("That measure is unavailable for this group and wave.")
        return _result(ctx, operation, args, measure=measure, unit=MEASURES[measure][0],
                       wave=wave, n=len(group), values={"value": round(float(value), 3)},
                       rule="existing dashboard or team scorecard aggregation",
                       source=MEASURES[measure][2],
                       caveat="Descriptive measure, not a tested relationship or cause.")
    if operation == "series":
        measure = str(args.get("measure", "q12_average"))
        group_by = str(args.get("group_by", "wave"))
        if measure not in MEASURES or group_by not in {"wave", "department", "team"}:
            raise EvidenceUnavailable("Choose a catalog measure grouped by wave, department or team.")
        if ctx.selected_team and group_by in {"department", "team"}:
            raise EvidenceUnavailable("This conversation is bound to one team; use a wave series.")
        if ctx.role == MANAGER and group_by == "department":
            raise EvidenceUnavailable("Department results are outside this account's scope.")
        if ctx.role == MANAGER and args.get("compare_to") == "company":
            raise EvidenceUnavailable("Company comparisons are outside Manager scope.")
        if group_by == "wave":
            data = _respondents(ctx.df)
            if ctx.selected_team:
                data = _group(ctx, data, "team", ctx.selected_team)
            elif ctx.role == MANAGER:
                data = _manager_reportable_rows(data, measure)
            labels = data["wave"].dropna().unique() if "wave" in data else [None]
            groups = [(label, data.loc[data["wave"].eq(label)] if label is not None else data)
                      for label in labels]
        else:
            data, _ = _wave_frame(ctx, args.get("wave"))
            column = "team_id" if group_by == "team" else "department"
            if column not in data:
                raise EvidenceUnavailable(f"This upload has no {column} grouping.")
            groups = list(data.groupby(column, dropna=True))
        rows = []
        compare_company = group_by == "wave" and bool(ctx.selected_team) and args.get("compare_to") == "company"
        for label, group in groups:
            if len(group) < MIN_TEAM_SIZE:
                continue
            try:
                # Reuse the same scalar operation, including its access and quality checks.
                scope = ("authorized_teams" if ctx.role == MANAGER else "company") if group_by == "wave" and not ctx.selected_team else (
                    "team" if group_by in {"team", "wave"} else "department")
                identifier = ctx.selected_team if group_by == "wave" else label
                result = execute(ctx, "metrics", {"measure": measure, "scope": scope,
                                                  "id": identifier,
                                                  "wave": label if group_by == "wave" else args.get("wave")})
                row = {group_by: _jsonable(label) if label is not None else "current survey",
                       "value": result["values"]["value"], "respondents": len(group)}
                if compare_company:
                    row["scope"] = ctx.selected_team
                rows.append(row)
                if compare_company:
                    baseline = execute(ctx, "metrics", {"measure": measure, "scope": "company",
                                                        "wave": label})
                    rows.append({group_by: row[group_by], "value": baseline["values"]["value"],
                                 "respondents": baseline["respondents"], "scope": "Company"})
            except EvidenceUnavailable:
                continue
        if not rows:
            raise EvidenceUnavailable("No group has a reportable result for that measure.")
        total_rows = len(rows)
        offset = max(0, min(int(args.get("offset", 0)), total_rows))
        rows = rows[offset:offset + max(1, min(int(args.get("limit", 25)), 30))]
        return _result(ctx, operation, args, measure=measure, unit=MEASURES[measure][0],
                       wave=args.get("wave", "available waves" if group_by == "wave" else latest_wave(ctx.df)),
                       rows=rows, values={"total_rows": total_rows,
                                          "scope": "all_my_teams" if ctx.role == MANAGER and not ctx.selected_team else
                                                   "selected_team" if ctx.selected_team else "organization"},
                       rule=f"Existing {measure} calculation grouped by {group_by}",
                       source=MEASURES[measure][2],
                       chart={"chart_type": "line" if group_by == "wave" else "bar",
                              "x": group_by, "y": "value",
                              "color": "scope" if compare_company else None},
                       caveat="Only groups with at least five respondents are shown; descriptive results are not causal.")
    if operation == "q12_items":
        scope = str(args.get("scope", "team" if ctx.selected_team else
                             "authorized_teams" if ctx.role == MANAGER else "company"))
        if scope not in {"team", "company", "authorized_teams"}:
            raise EvidenceUnavailable("Q12 item comparisons support teams or company.")
        data, wave = _wave_frame(ctx, args.get("wave"))
        if ctx.role == MANAGER:
            data = _manager_reportable_rows(data)
        group = _group(ctx, data, scope, args.get("id") or ctx.selected_team)
        items = [i for i in Q12_ITEMS if i in data]
        company_items = item_results(data)["table"].set_index("item")
        if scope == "team":
            card = team_scorecard(data, ctx.analysis)
            selected = card.loc[card["team_id"].astype(str).str.upper().eq(
                str(args.get("id") or ctx.selected_team).upper())]
            if selected.empty:
                raise EvidenceUnavailable("The selected team has no reportable Q12 scorecard in this wave.")
            team_scores = selected.iloc[0]
        rows = []
        for item in items:
            own = pd.to_numeric(group[item], errors="coerce").dropna()
            company = pd.to_numeric(data[item], errors="coerce").dropna()
            if len(own) < MIN_TEAM_SIZE or len(company) < MIN_TEAM_SIZE:
                continue
            score = float(team_scores[item]) if scope == "team" else float(company_items.loc[item, "average"])
            baseline = float(company_items.loc[item, "average"])
            rows.append({"item": item, "label": ITEM_LABELS[item],
                         "score": round(score, 2),
                         ("authorized_scope_score" if ctx.role == MANAGER else "company_score"): round(baseline, 2),
                         "gap": round(score - baseline, 2), "respondents": len(own),
                         "missing": len(group) - len(own)})
        if not rows:
            raise EvidenceUnavailable("No item has enough nonmissing answers to report.")
        basis = str(args.get("rank_by", "lowest_score" if ctx.role == MANAGER or scope == "company" else "company_gap"))
        if basis not in {"company_gap", "scope_gap", "lowest_score", "item_order"}:
            raise EvidenceUnavailable("Use company gap or absolute score as the ranking basis.")
        if ctx.role == MANAGER and basis == "company_gap":
            raise EvidenceUnavailable("Company item scores are outside Manager scope; use lowest_score or scope_gap across your teams.")
        if ctx.role == MANAGER and ctx.selected_team and basis == "scope_gap":
            raise EvidenceUnavailable("The selected team cannot be compared with itself; use lowest_score.")
        if ctx.role != MANAGER and basis == "scope_gap":
            raise EvidenceUnavailable("Use company_gap for this role's company comparison.")
        if scope == "company" and basis == "company_gap":
            raise EvidenceUnavailable("The company cannot be compared with itself; use lowest_score.")
        rows.sort(key=lambda r: r["gap"] if basis in {"company_gap", "scope_gap"} else r["score"] if basis == "lowest_score" else r["item"])
        limit = max(1, min(int(args.get("limit", 12)), 12))
        return _result(ctx, operation, args, measure="Q12 item mean", unit="Q12 points",
                       wave=wave, n=len(group), rows=rows[:limit],
                       missing={"suppressed_items": len(items) - len(rows)},
                       rule=f"Item means ranked by {basis}; negative gap is below {'authorized manager scope' if ctx.role == MANAGER else 'company'}",
                       caveat="Descriptive scores; Team drill-down Priority has a separate rule.",
                       source="Team drill-down" if scope == "team" else "Overview",
                       ranking_basis="q12_descriptive", display_limit=limit,
                       chart={"chart_type": "bar", "x": "item", "y": "score"})
    if operation == "team_evidence":
        if ctx.role == MANAGER:
            raise EvidenceUnavailable(
                "Company-based Priority and Needs attention rules are outside "
                "Manager scope; use team engagement, change, forecast, or Coach evidence.")
        team = str(args.get("team_id") or ctx.selected_team or "").upper()
        data, _ = _wave_frame(ctx)
        _group(ctx, data, "team", team)
        record = build_team_record(ctx.df, ctx.analysis, team, ctx.health_report)
        if record["status"] != "ready":
            raise EvidenceUnavailable(record.get("message", "Team evidence is unavailable."))
        facts = record["evidence"]["team_drilldown"]
        return _result(ctx, operation, args, measure="Team drill-down flags", unit="rule status",
                       wave=facts["priority_model_wave"], n=facts["respondents_in_priority_model_wave"],
                       values=facts, rule="Priority observed criteria; separate Needs attention risk bands",
                       caveat=facts["interpretation_limit"], source="Team drill-down",
                       evidence_type="observed rule and separate modeled risk")
    if operation == "coach_basis":
        team = str(args.get("team_id") or ctx.selected_team or "").upper()
        data, focus_wave = _wave_frame(ctx, latest_wave(ctx.df))
        _group(ctx, data, "team", team)
        brief = team_goal_brief(ctx.df, team, ctx.analysis,
                               manager_scope=ctx.role == MANAGER,
                               goal=args.get("goal"))
        return _result(ctx, operation, args, measure="suggested practices", unit="proposal",
                       wave=focus_wave, n=brief.get("focus_respondents", brief["employees"]),
                       values={"focus": brief["focus"], "actions": brief["actions"],
                               "questions": brief["questions"], "goal": brief["planning_goal"],
                               "goal_source": brief["goal_source"],
                               "practice_provenance": brief["practice_provenance"],
                               "planning_limit": brief["planning_limit"],
                               "focus_basis": brief.get("focus_basis", "existing team scorecard focus"),
                                "focus_survey_wave": focus_wave,
                                "focus_respondents": brief.get("focus_respondents", brief["employees"]),
                                "outcomes_wave": brief.get("outcomes_wave"),
                                "outcomes_state": "available" if brief.get("outcomes") else "unavailable",
                                "risk_state": "available" if brief.get("risk") else "unavailable",
                               "comparison_population": "authorized manager scope" if ctx.role == MANAGER else "company"},
                       rule="Manager Coach focus and project-written ACTION_LIBRARY",
                       caveat="Discuss and test these practices; they are not proven remedies or externally prescribed. Manager baselines use only authorized teams.",
                       source="Manager Coach", evidence_type="suggested practice")
    if operation == "strengths":
        if ctx.role == MANAGER:
            raise EvidenceUnavailable("Strengths chat is outside Manager Tools access.")
        if ctx.strengths_source == "demo":
            return _result(ctx, operation, args, measure="strengths profile", unit="demo",
                           rule="Demonstration strengths are not organizational evidence",
                           source="Strengths", availability="blocked", quality="demo_only",
                           values={"source_kind": "demo"}, evidence_type="demonstration")
        if not ctx.strengths_data or ctx.strengths_source not in {"upload", "file"}:
            return _result(ctx, operation, args, measure="strengths profile", unit="themes",
                           rule="Explicit strengths source required", source="Strengths",
                           availability="unassessable", quality="missing_source",
                           evidence_type="descriptive measure")
        if args.get("scope") == "teams":
            profiles = team_profiles(ctx.strengths_data, ctx.df,
                                     team_scorecard(ctx.df, ctx.analysis))
            offset = max(0, min(int(args.get("offset", 0)), len(profiles)))
            limit = max(1, min(int(args.get("limit", 12)), 20))
            columns = [column for column in
                       ("team_id", "department", "people_with_strengths",
                        "lead_domain", "top_themes", "focus_item", "focus_label",
                        "coverage") if column in profiles]
            return _result(ctx, operation, args, measure="reportable team strengths",
                           unit="team profiles", wave=model_wave(ctx.df),
                           rows=profiles.iloc[offset:offset + limit][columns],
                           values={"team_count": len(profiles), "offset": offset},
                           rule="Existing strengths team_profiles with five-person minimum",
                           source="Strengths", evidence_type="descriptive measure",
                           availability="available" if not profiles.empty else "zero_matches",
                           display_limit=limit,
                           caveat="A descriptive profile, not proof that a suggested practice will work.")
        team = str(args.get("team_id") or ctx.selected_team or "").upper()
        if team:
            _group(ctx, _wave_frame(ctx, model_wave(ctx.df))[0], "team", team)
            profiles = team_profiles(ctx.strengths_data, ctx.df,
                                     team_scorecard(ctx.df, ctx.analysis))
            selected = profiles.loc[profiles["team_id"].astype(str).str.upper().eq(team)]
            if selected.empty:
                return _result(ctx, operation, args, measure="team strengths", unit="themes",
                               wave=model_wave(ctx.df), rule="Five or more supplied strengths profiles per team",
                               source="Strengths", availability="suppressed",
                               evidence_type="descriptive measure")
            row = selected.iloc[0]
            values = {key: _jsonable(row.get(key)) for key in
                      ("team_id", "people_with_strengths", "lead_domain", "top_themes",
                       "coverage", "focus_item", "focus_label")}
            return _result(ctx, operation, args, measure="team strengths", unit="themes",
                           wave=model_wave(ctx.df), n=values["people_with_strengths"],
                           values=values, rule="Existing strengths team_profiles with five-person minimum",
                           source="Strengths", evidence_type="descriptive measure",
                           caveat="A descriptive profile, not proof that a suggested practice will work.")
        company = company_profile(ctx.strengths_data)
        return _result(ctx, operation, args, measure="company strengths", unit="theme share",
                       wave=model_wave(ctx.df), n=ctx.strengths_data.get("people"),
                       rows=company["top_themes"].head(10),
                       values={"mix": company["mix"], "people": company["people"]},
                       rule="Existing strengths company_profile from explicitly supplied source",
                       source="Strengths", evidence_type="descriptive measure")
    if operation == "strengths_pilot":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("This Strengths comparison is outside this conversation's scope.")
        if ctx.strengths_source == "demo":
            return _result(ctx, operation, args, measure="strengths coaching comparison",
                           unit="Q12 points", rule="Demonstration strengths are not organizational evidence",
                           source="Strengths", availability="blocked", quality="demo_only",
                           evidence_type="demonstration")
        if not ctx.strengths_data or ctx.strengths_source not in {"upload", "file"}:
            return _result(ctx, operation, args, measure="strengths coaching comparison",
                           unit="Q12 points", rule="Explicit strengths source required",
                           source="Strengths", availability="unassessable",
                           missing={"required": "supplied strengths and coaching records"},
                           evidence_type="descriptive wave comparison")
        measure = str(args.get("measure", "Q03"))
        if measure not in {"Q03", "engagement"}:
            raise EvidenceUnavailable("Choose Q03 or overall engagement for this comparison.")
        pilot = pilot_effect(ctx.df, ctx.strengths_data, measure)
        summary = {key: pilot[key] for key in
                   ("status", "text", "effect", "range", "coached_teams", "other_teams", "measure")
                   if key in pilot}
        return _result(ctx, operation, args, measure="strengths coaching comparison",
                       unit="Q12 points", wave=model_wave(ctx.df), values=summary,
                       rule="Existing strengths.pilot_effect coached-versus-comparison team change",
                       source="Strengths", evidence_type="descriptive wave comparison",
                       availability="unassessable" if pilot["status"] == "no_pilot" else "available",
                       caveat="An observational comparison; it cannot establish that coaching caused the difference.")
    if operation == "scenario":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Scenarios are outside this conversation's scope.")
        if ctx.analysis is None:
            return _result(ctx, operation, args, measure="engagement scenario",
                           unit=ctx.assumptions.currency, wave=model_wave(ctx.df),
                           rule="Existing scenario.simulate and contributions",
                           source="Scenarios", availability="unassessable",
                           missing={"required": "tested outcome analysis"},
                           evidence_type="modeled scenario")
        lifts = args.get("lifts")
        if (not isinstance(lifts, dict) or not 1 <= len(lifts) <= 4 or
                any(item not in Q12_ITEMS or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or not 0.1 <= value <= 1.0
                    for item, value in lifts.items())):
            raise EvidenceUnavailable("Choose one to four Q12 items with a lift between 0.1 and 1.0 points.")
        who = args.get("who", "low")
        if who not in {"low", "everyone"}:
            raise EvidenceUnavailable("Choose low scorers or everyone for the scenario.")
        department = args.get("department")
        if department is not None:
            _group(ctx, _wave_frame(ctx)[0], "department", department)
        ramp = args.get("ramp_months", 6)
        quarters = args.get("quarters", 4)
        if (type(ramp) is not int or not 0 <= ramp <= 12 or
                type(quarters) is not int or quarters not in {4, 8}):
            raise EvidenceUnavailable("Choose a build-up of 0 to 12 months and a 4- or 8-quarter view.")
        simulation = simulate(ctx.df, ctx.analysis, lifts, ctx.assumptions,
                              who, department, ramp, quarters)
        parts = (contributions(ctx.df, ctx.analysis, lifts, ctx.assumptions,
                               who, department) if len(lifts) > 1 else pd.DataFrame())
        has_link = any(bool(items) for items in simulation.get("moved", {}).values())
        unverified = simulation.get("unverified") or {}
        assumptions = {"salary": ctx.assumptions.avg_salary,
                       "replacement_pct": ctx.assumptions.replacement_cost_pct,
                       "day_cost": ctx.assumptions.day_cost,
                       "rating_point_value": ctx.assumptions.value_per_rating_point,
                       "headcount": ctx.assumptions.headcount,
                       "currency": ctx.assumptions.currency}
        return _result(ctx, operation, args, measure="engagement scenario",
                       unit=ctx.assumptions.currency, wave=model_wave(ctx.df),
                       rows=simulation["path"],
                       values={"simulation": simulation, "contributions": parts},
                       rule="Existing scenario.simulate and contributions",
                       source="Scenarios", assumptions=assumptions,
                       availability="available" if has_link else "unassessable",
                       missing={"unverified_links": unverified} if unverified else None,
                       quality="tested_associations" if has_link else "no_verified_link",
                       caveat="Hypothetical modeled association, not a guaranteed outcome or causal effect.",
                       evidence_type="modeled scenario")
    if operation == "financial_scenario":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Financial Impact is outside this conversation's scope.")
        if ctx.analysis is None:
            return _result(ctx, operation, args, measure="priced engagement factors",
                           unit=ctx.assumptions.currency + " per year",
                           wave=model_wave(ctx.df), rows=[],
                           rule="Existing factor_value and factor_value_range",
                           source="Financial Impact", availability="unassessable",
                           missing={"required": "reportable tested outcome findings"},
                           evidence_type="modeled financial estimate")
        traps = ctx.traps if ctx.traps is not None else run_trap_checks(
            ctx.df, ctx.analysis.get("findings"))
        ranked = factor_value(ctx.df, ctx.analysis, ctx.assumptions, traps)
        ranges = factor_value_range(ctx.df, ctx.analysis, ctx.assumptions, traps)
        has_priced_factor = not ranked.empty and ranked["yearly_value"].gt(0).any()
        modeled = analysis_frame(ctx.df)
        used_outcomes = set(", ".join(ranked["outcomes"].dropna().astype(str)).split(", ")) \
            if "outcomes" in ranked else set()
        partial_coverage = {}
        for outcome, column in (("turnover", "left_voluntarily_12m"),
                                ("absence", "unplanned_absence_days_6m"),
                                ("performance", "performance_rating")):
            if outcome in used_outcomes and column in modeled and len(modeled):
                observed = pd.to_numeric(modeled[column], errors="coerce").notna().sum()
                if 0 < observed < len(modeled):
                    partial_coverage[outcome] = {"observed": int(observed),
                                                 "population": len(modeled)}
        assumptions = {"salary": ctx.assumptions.avg_salary,
                       "replacement_pct": ctx.assumptions.replacement_cost_pct,
                       "day_cost": ctx.assumptions.day_cost,
                       "rating_point_value": ctx.assumptions.value_per_rating_point,
                       "headcount": ctx.assumptions.headcount,
                       "currency": ctx.assumptions.currency}
        return _result(ctx, operation, args, measure="priced engagement factors",
                       unit=ctx.assumptions.currency + " per year",
                       wave=model_wave(ctx.df), rows=ranked,
                       values={"ranges": ranges},
                       rule="Existing factor_value and factor_value_range",
                       source="Financial Impact",
                       availability=("blocked" if ranked.empty else
                                     "available" if has_priced_factor else "zero_matches"),
                       quality="no_verified_factor" if ranked.empty else "reportable",
                       missing={"partial_coverage": partial_coverage} if partial_coverage else None,
                       assumptions=assumptions,
                       caveat="Modeled opportunity from observed associations, not measured profit or guaranteed savings.",
                       evidence_type="modeled financial estimate",
                       ranking_basis="yearly_modeled_value")
    if operation == "financial_receipt":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Financial Impact is outside this conversation's scope.")
        kind = str(args.get("measure", "total_people_cost"))
        a = ctx.assumptions
        costs = current_costs(ctx.df, a)
        missing_cost_outcomes = [label for label, field in
                                 (("turnover", "turnover_cost"), ("absence", "absence_cost"))
                                 if field not in costs]
        assumptions = {"salary": a.avg_salary, "replacement_pct": a.replacement_cost_pct,
                       "day_cost": a.day_cost, "headcount": costs["headcount"],
                       "survey_sample": costs["sample"], "headcount_scale": a.scale(costs["sample"]),
                       "workdays_per_year": WORKDAYS_PER_YEAR,
                       "rating_point_value": a.value_per_rating_point}
        if kind == "department_costs":
            no_observed_cost = not {"turnover_cost", "absence_cost"} & costs.keys()
            no_department = "department" not in analysis_frame(ctx.df)
            departments = (department_costs(ctx.df, a)
                           if not no_observed_cost and not no_department
                           else pd.DataFrame())
            offset = max(0, min(int(args.get("offset", 0)), len(departments)))
            limit = max(1, min(int(args.get("limit", 30)), 30))
            return _result(ctx, operation, args, measure=kind, unit=a.currency + " per year",
                           wave=model_wave(ctx.df), n=costs["sample"],
                           rows=departments.iloc[offset:offset + limit],
                           values={"department_count": len(departments), "offset": offset},
                           availability="unassessable" if no_observed_cost or no_department else "available",
                           display_limit=limit,
                           missing={"outcomes": missing_cost_outcomes,
                                    "required": "department" if no_department else None}
                           if missing_cost_outcomes or no_department else None,
                           rule="Department shares of observed leavers and absence days × company costs",
                           assumptions=assumptions, source="Financial Impact",
                           caveat="Cost estimates, not measured profit.",
                           evidence_type="modeled financial estimate")
        formulas = {"total_people_cost": ("total_cost", "turnover cost + absence cost"),
                    "voluntary_turnover": ("turnover_cost", "annualized leavers × salary × replacement percentage"),
                    "unplanned_absence": ("absence_cost", "six-month absence days × 2 × cost per day")}
        if kind in formulas:
            key, formula = formulas[kind]
            if key not in costs:
                raise EvidenceUnavailable("The required observed outcome is unavailable.")
            no_cost_outcomes = (kind == "total_people_cost" and
                                not {"turnover_cost", "absence_cost"} & costs.keys())
            values = {"result": None if no_cost_outcomes else costs[key], "formula": formula,
                      "all_costs": costs,
                      "components": {k: costs[k] for k in ("turnover_cost", "absence_cost") if k in costs},
                      "missing_outcomes": missing_cost_outcomes,
                      "leavers": costs.get("leavers"), "absence_days": costs.get("absence_days"),
                      "sample": costs["sample"], "scaled_headcount": costs["headcount"]}
        elif kind == "modeled_yearly_value":
            if ctx.analysis is None:
                raise EvidenceUnavailable("Modeled value needs reportable outcome-model results.")
            modeled = engagement_value(ctx.df, ctx.analysis, a)
            values = {"result": modeled["total"], "scenarios": modeled["scenarios"],
                      "model_inputs": dollar_impact(ctx.analysis, ctx.df, a.avg_salary,
                                                   a.replacement_cost_pct),
                      "formula": "sum of eligible modeled turnover, absence and optional productivity scenarios"}
        else:
            raise EvidenceUnavailable("Choose current turnover, absence, total cost, modeled value or department costs.")
        return _result(ctx, operation, args, measure=kind, unit=a.currency + " per year",
                       wave=model_wave(ctx.df), n=costs["sample"], values=values,
                       availability="unassessable" if kind == "total_people_cost" and no_cost_outcomes else "available",
                       missing={"outcomes": values.get("missing_outcomes")}
                       if values.get("missing_outcomes") else None,
                       rule="src.tools.financial current_costs/engagement_value",
                       assumptions=assumptions, source="Financial Impact",
                       caveat="Estimate or modeled opportunity, not measured profit or guaranteed savings.",
                       evidence_type="modeled financial estimate")
    if operation == "rank_teams":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Cross-team ranking is outside this conversation's scope.")
        basis = str(args.get("basis", "strategy"))
        limit = max(1, min(int(args.get("limit", 25 if basis == "heatmap" else 3)), 25))
        offset = max(0, int(args.get("offset", 0)))
        model_data = analysis_frame(ctx.df)
        observed = [field for field in ("left_voluntarily_12m", "unplanned_absence_days_6m")
                    if field in model_data and
                    pd.to_numeric(model_data[field], errors="coerce").notna().any()]
        priority_card = team_scorecard(ctx.df, ctx.analysis) if basis == "priority" else None
        if priority_card is not None and priority_card.empty:
            return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                           wave=model_wave(ctx.df), rows=[],
                           rule="Eligible Priority teams ranked by existing score",
                           source="Team drill-down", availability="suppressed",
                           missing={"required": "reportable team Q12 results"},
                           ranking_basis="priority", display_limit=limit,
                           evidence_type="decision rule")
        if basis in {"strategy", "priority"} and (not observed or ctx.analysis is None):
            return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                           wave=model_wave(ctx.df), rows=[],
                           rule="Existing outcome-backed decision rule",
                           source="Strategy" if basis == "strategy" else "Team drill-down",
                           availability="unassessable", missing={"required": (
                               "tested outcome analysis" if ctx.analysis is None else
                               "observed turnover or absence")},
                           ranking_basis=basis, display_limit=limit,
                           caveat="Survey-only Q12 ordering is descriptive and cannot establish this rule.",
                           evidence_type="decision rule")
        if basis == "strategy":
            strategy_story = build_action_story(ctx.df, ctx.analysis, ctx.change, ctx.assumptions)
            table = strategy_story["start_here"]
            rule, source = "At least two Strategy lists; most lists first, then extra cost", "Strategy"
            if strategy_story.get("start_availability") == "unassessable":
                return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                               wave=model_wave(ctx.df), rows=[], rule=rule, source=source,
                               availability="unassessable", ranking_basis="strategy",
                               missing={"required": "at least two assessable Strategy inputs"},
                               decision_cap=MAX_START_TEAMS, display_limit=limit,
                               evidence_type="decision rule")
        elif basis == "priority":
            table = priority_card.loc[priority_card["priority"]]
            rule, source = "Eligible Priority teams ranked by existing score", "Team drill-down"
        elif basis in {"watchlist", "heatmap"}:
            card = team_scorecard(ctx.df, ctx.analysis)
            risks = {}
            for outcome, column in (("turnover", "left_voluntarily_12m"),
                                    ("absence", "unplanned_absence_days_6m")):
                if column in ctx.df:
                    try:
                        risks[outcome] = team_risk(ctx.df, outcome, health_report=ctx.health_report)
                    except ValueError:
                        pass
            table = team_watchlist(card, risks)
            if basis == "heatmap":
                projection = heatmap_projection(ctx.df, table)
                table = projection["rows"]
                rule = projection["rule"]
            else:
                rule = "Watchlist urgency: Priority plus useful-model High/Elevated risk bands; Q12 breaks ties"
            source = "Team drill-down"
        elif basis == "productivity":
            if ("performance_rating" not in model_data or
                    not pd.to_numeric(model_data["performance_rating"], errors="coerce").notna().any()):
                return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                               wave=model_wave(ctx.df), rows=[],
                               rule="Recommendations estimated performance-rating gain",
                               source="Recommendations", availability="unassessable",
                               missing={"required": "observed performance ratings"},
                               ranking_basis=basis, display_limit=limit,
                               evidence_type="modeled opportunity")
            lever_result = execute(ctx, "recommendation_levers", {})
            levers = pd.DataFrame(lever_result["rows"])
            if levers.empty:
                return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                               wave=model_wave(ctx.df), rows=[],
                               rule="Recommendations estimated performance-rating gain",
                               source="Recommendations", availability="blocked",
                               quality="no_verified_performance_lever",
                               missing={"required": "verified performance association"},
                               ranking_basis=basis, display_limit=limit,
                               evidence_type="modeled opportunity")
            risks = {}
            for outcome, column in (("turnover", "left_voluntarily_12m"),
                                    ("absence", "unplanned_absence_days_6m")):
                if column in ctx.df:
                    try:
                        risks[outcome] = team_risk(ctx.df, outcome, health_report=ctx.health_report)
                    except ValueError:
                        pass
            table = team_plans(ctx.df, levers, risks)
            rule, source = "Recommendations estimated performance-rating gain", "Recommendations"
            if table.empty:
                return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                               wave=latest_wave(ctx.df), rows=[], rule=rule, source=source,
                               availability="suppressed",
                               missing={"required": "reportable team performance and Q12 item cells"},
                               ranking_basis=basis, display_limit=limit,
                               evidence_type="modeled opportunity")
        else:
            raise EvidenceUnavailable("Choose Strategy, Priority, watchlist or productivity ranking.")
        if table is None or table.empty:
            if basis in {"strategy", "priority", "productivity"}:
                return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                               wave=model_wave(ctx.df), rows=[], values={"total_matches": 0},
                               rule=rule, source=source,
                               availability="zero_matches", ranking_basis=basis,
                               decision_cap=MAX_START_TEAMS if basis == "strategy" else None,
                               display_limit=limit, evidence_type="decision rule")
            raise EvidenceUnavailable("No reportable teams are available for this ranking.")
        if offset >= len(table):
            return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                           wave=model_wave(ctx.df), rows=[],
                           values={"total_rows": len(table), "total_matches": len(table)},
                           rule=rule, source=source, ranking_basis=basis,
                           display_limit=limit,
                           caveat="This page is past the end of the available results.")
        card = team_scorecard(ctx.df, ctx.analysis)
        card = card.set_index("team_id") if not card.empty else card
        rows = []
        if basis == "heatmap":
            items = [item for item in Q12_ITEMS if item in table]
            columns = ["team_id", "urgency", "q12_average", "priority", *items]
            return _result(ctx, operation, args, measure="team heatmap", unit="Q12 points",
                           wave=model_wave(ctx.df), rows=table[columns].iloc[offset:offset + limit],
                           values={"total_rows": len(table)},
                           rule=rule, source=source, ranking_basis=projection["ranking_basis"],
                           display_limit=limit,
                           missing={"suppressed_item_cells": projection["suppressed_item_cells"]}
                           if projection["suppressed_item_cells"] else None,
                           caveat="Cells with fewer than five nonmissing answers are suppressed; Q12 ordering is descriptive.",
                           evidence_type="descriptive survey ranking")
        if basis == "productivity":
            columns = [name for name in
                       ("team_id", "department", "people", "performance", "start_with",
                        "team_score", "company_score", "estimated_gain", "tier",
                        "evidence", "source") if name in table]
            return _result(ctx, operation, args, measure="Recommendations team opportunities",
                           unit="estimated rating points", wave=latest_wave(ctx.df),
                           rows=table[columns].iloc[offset:offset + limit],
                           values={"total_rows": len(table)}, rule=rule, source=source,
                           ranking_basis="estimated_performance_gain", display_limit=limit,
                           caveat="Estimated gains from observed associations, not guaranteed improvements.",
                           evidence_type="modeled opportunity")
        for _, row in table.iloc[offset:offset + limit].iterrows():
            team = str(row["team_id"])
            if team not in card.index:
                continue
            focus = card.loc[team]
            if isinstance(focus, pd.DataFrame):
                focus = focus.iloc[0]
            rows.append({"team_id": team, "department": row.get("department"),
                         "focus_item": focus["focus_item"],
                         "focus_label": focus["focus_label"],
                         "suggested_action": manager_brief(ctx.df, team, ctx.analysis)["actions"][0],
                         "basis": row.get("why", rule),
                         "priority": row.get("priority"),
                         "needs_attention": row.get("needs_attention"),
                         "turnover_risk": row.get("turnover_risk"),
                         "absence_risk": row.get("absence_risk")})
        if not rows:
            raise EvidenceUnavailable("No ranked team has a reportable scorecard result in this wave.")
        return _result(ctx, operation, args, measure="team ranking", unit="ordered teams",
                       wave=model_wave(ctx.df), rows=rows,
                       values={"total_matches": len(table), "total_rows": len(table)},
                       rule=rule, source=source,
                       ranking_basis=basis, display_limit=limit,
                       decision_cap=(MAX_START_TEAMS if basis == "strategy" else
                                     max(5, int(round(len(card) * PRIORITY_SHARE)))
                                     if basis == "priority" else None),
                       caveat="App rankings differ. Actions are project-written suggestions, not proven remedies.",
                       evidence_type="decision rule and suggested practice")
    if operation == "findings":
        if ctx.analysis is None:
            raise EvidenceUnavailable("This upload has no reportable tested associations.")
        findings = ctx.analysis.get("findings")
        if not isinstance(findings, pd.DataFrame) or findings.empty:
            raise EvidenceUnavailable("No tested finding is available.")
        if args.get("outcome"):
            findings = findings.loc[findings["outcome"].astype(str).eq(str(args["outcome"]))]
        if "robustness_status" in findings:
            findings = findings.loc[findings["robustness_status"].eq("ROBUST")]
        from src.agent import analysis_allowed_outcomes
        allowed = analysis_allowed_outcomes(ctx.analysis)
        if "outcome" in findings and allowed is not None:
            findings = findings.loc[findings["outcome"].isin(allowed)]
        if findings.empty:
            raise EvidenceUnavailable("No finding for that outcome passed the available checks.")
        columns = [c for c in ("item", "outcome", "effect", "p_value", "q_value", "passed") if c in findings]
        rows = findings[columns].head(max(1, min(int(args.get("limit", 12)), 20)))
        return _result(ctx, operation, args, measure="tested association",
                       unit="model-specific effect", wave=model_wave(ctx.df),
                       n=ctx.analysis.get("sample_size"), rows=rows,
                       rule="existing outcome model and quality checks", source="Outcomes",
                       caveat="Associations do not prove cause and effect; inspect Trust for model checks.",
                       evidence_type="tested association")
    if operation == "change":
        if len(survey_waves(ctx.df)) < 2:
            raise EvidenceUnavailable("A wave comparison needs at least two survey waves.")
        kind = str(args.get("kind", "items"))
        if kind == "teams":
            if ctx.role == MANAGER or ctx.selected_team:
                raise EvidenceUnavailable("Cross-team change is outside this conversation's scope.")
            table = team_change(ctx.df, before=args.get("before"), after=args.get("after"))
            if table.empty:
                return _result(ctx, operation, args, measure="team Q12 change",
                               unit="Q12 points", rows=[],
                               wave=f"{args.get('before')} to {args.get('after')}",
                               values={"team_count": 0},
                               rule="Same team ID with at least five respondents in each wave",
                               source="Teams that moved", availability="suppressed",
                               missing={"required": "reportable team results in both waves"},
                               evidence_type="descriptive wave comparison")
            n = max(1, min(int(args.get("extremes", 8)), 10))
            rows = pd.concat([table.head(n), table.tail(n)]).drop_duplicates("team_id")
            return _result(ctx, operation, args, measure="team Q12 change",
                           unit="Q12 points", rows=rows,
                           values={"team_count": len(table), "story": explain_team_change(table)},
                           wave=f"{args.get('before')} to {args.get('after')}",
                           rule="Same team ID with at least five respondents in each wave",
                           source="Teams that moved",
                           evidence_type="descriptive wave comparison",
                           ranking_basis="largest_falls_and_rises",
                           display_limit=2 * n,
                           caveat="Team membership may change between waves; this is descriptive change.")
        if kind != "items":
            raise EvidenceUnavailable("Choose item change or reportable team change.")
        data = ctx.df
        if ctx.selected_team:
            for selected_wave in survey_waves(data):
                wave_data, _ = _wave_frame(ctx, selected_wave)
                _group(ctx, wave_data, "team", ctx.selected_team)
            data = data.loc[data["team_id"].astype(str).str.upper().eq(ctx.selected_team)]
        same = bool(args.get("same_employees", False)) and "employee_id" in data
        result = item_change(data, same_employees=same, before=args.get("before"),
                             after=args.get("after"))
        rows = result["table"]
        rows = rows.loc[rows["n"].ge(MIN_TEAM_SIZE)]
        if rows.empty or not rows["measure"].eq(INDEX).any():
            return _result(ctx, operation, args, measure="Q12 item change", unit="Q12 points",
                           wave=f"{result['before']} to {result['after']}", rows=[],
                           values={"reason": "No Q12 comparison has five reportable responses in both waves."},
                           rule="Existing paired or Welch comparison with multiple-test adjustment",
                           source="Teams that moved" if ctx.selected_team else "Trends",
                           availability="suppressed",
                           missing={"required": "five comparable responses per displayed item"},
                           evidence_type="descriptive wave comparison")
        return _result(ctx, operation, args, measure="Q12 item change", unit="Q12 points",
                       wave=f"{result['before']} to {result['after']}",
                       n=result["n_employees"], rows=rows.head(13),
                       values={"before": result["before"], "after": result["after"],
                               "same_employees": result["same_employees"],
                               "n_employees": result["n_employees"]},
                       rule="Existing paired or Welch comparison with multiple-test adjustment",
                       source="Teams that moved" if ctx.selected_team else "Trends",
                       caveat="A changed team composition can affect a between-wave comparison.")
    if operation == "group_risk":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Group-wide risk is outside this conversation's scope.")
        group = str(args.get("group", "department"))
        if group not in {"department", "role_level", "pay_band", "shift_type"} or group not in ctx.df:
            raise EvidenceUnavailable("Choose an available authorized group.")
        try:
            risk = employee_risk_by_group(ctx.df, group, health_report=ctx.health_report)
        except ValueError:
            return _result(ctx, operation, args, measure="group turnover risk", unit="model status",
                           wave={"survey": latest_wave(ctx.df), "model": model_wave(ctx.df)},
                           values={"status": "unavailable", "status_text": "Required outcomes or model inputs are unavailable."},
                           rule="Existing employee_risk_by_group quality gate", source="Predictions & Risk",
                           availability="unassessable", quality="unavailable",
                           model_state="unavailable", evidence_type="prediction")
        status = str(risk.get("status", "unavailable"))
        values = {key: value for key, value in risk.items() if key != "table"}
        return _result(ctx, operation, args, measure="group turnover risk", unit="group model output",
                       wave={"survey": latest_wave(ctx.df), "model": model_wave(ctx.df)},
                       rows=risk.get("table") if status == "useful" else [], values=values,
                       rule="Existing employee_risk_by_group model and quality checks",
                       source="Predictions & Risk", quality=status,
                       availability="available" if status == "useful" else "blocked",
                       model_state=status, ranking_basis="modeled_group_risk" if status == "useful" else None,
                       caveat="Group prediction, not an individual conclusion or guaranteed outcome.",
                       evidence_type="prediction")
    if operation == "forecast":
        data = ctx.df
        group = args.get("group")
        value = args.get("value")
        if group is not None:
            if group not in {"department", "team_id"} or group not in data:
                raise EvidenceUnavailable("Choose an available forecast scope.")
            if ctx.role == MANAGER and group == "department":
                raise EvidenceUnavailable("Department forecasts are outside Manager scope.")
            if ctx.selected_team and (group != "team_id" or str(value).upper() != ctx.selected_team):
                raise EvidenceUnavailable("This conversation is bound to its selected team.")
            if group == "team_id":
                _group(ctx, _wave_frame(ctx)[0], "team", value)
        if ctx.selected_team:
            data = _group(ctx, data, "team", ctx.selected_team)
        result = forecast_engagement(data, group, value)
        if not result.get("available"):
            return _result(ctx, operation, args, measure="next-wave Q12 forecast",
                           unit="Q12 points", wave={"survey": latest_wave(ctx.df), "model": model_wave(ctx.df)},
                           rows=result.get("history"),
                           values={"available": False, "n_waves": result.get("n_waves", 0),
                                   "reason": result.get("reason", "A reportable forecast is unavailable.")},
                           rule="Existing backtested forecast requires sufficient reportable waves",
                           source="Predictions & Risk", availability="unassessable",
                           model_state="insufficient_history", evidence_type="prediction")
        chart_rows = _jsonable(result["history"])
        chart_rows.append({
            "wave": _jsonable(result["next_wave"]),
            "mean": _jsonable(result["forecast"]),
            "size": None,
            "is_forecast": True,
            "low": _jsonable(result["low"]),
            "high": _jsonable(result["high"]),
        })
        for row in chart_rows[:-1]:
            row["is_forecast"] = False
        return _result(ctx, operation, args, measure="next-wave Q12 forecast",
                       unit="Q12 points", wave=result["next_wave"],
                       n=int(result["history"].iloc[-1]["size"]),
                       values={"available": True, "next_wave": result["next_wave"],
                               "forecast": result["forecast"], "low": result["low"],
                               "high": result["high"], "method": result["method"],
                               "backtest_mae": result["backtest_mae"],
                               "n_waves": result["n_waves"]},
                       rows=chart_rows,
                       rule="Backtested trend versus last-value method; lower error wins",
                       source="Predictions & Risk",
                       chart={"chart_type": "line", "x": "wave", "y": "mean"},
                       caveat="Forecast with an uncertainty interval, not a guaranteed outcome.",
                       evidence_type="prediction")
    if operation == "methodology":
        name = str(args.get("name", "priority"))
        rules = {
            "engagement": ("Q12 item means and the configured engaged threshold from visualization.add_engagement_status",
                           "Overview"),
            "priority": ("team_scorecard: eligible focus item in the lower quarter and worse observed turnover or absence; cap is a maximum",
                         "Team drill-down"),
            "forecast": ("forecast_engagement: backtest straight-line trend and last value, choose lower error and report an interval",
                         "Predictions & Risk"),
            "financial": ("current_costs and engagement_value: observed annualized costs and separate model-based opportunities using displayed assumptions",
                          "Financial Impact"),
        }
        if name not in rules:
            raise EvidenceUnavailable("That methodology is not documented in the available catalog.")
        rule, source = rules[name]
        if ctx.role == MANAGER and name in {"financial", "priority"}:
            raise EvidenceUnavailable("That methodology is outside this role's view.")
        return _result(ctx, operation, args, measure=f"{name} methodology", unit="rule",
                       values={"description": rule}, rule=rule, source=source,
                       caveat="Method description; the result must still be retrieved for the current scope and wave.")
    if operation == "section":
        if ctx.role == MANAGER or ctx.selected_team:
            raise EvidenceUnavailable("Use scoped measures and team evidence in this conversation.")
        from src.tools.agent_context import BUILDERS, build_context
        name = str(args.get("name", "overview"))
        if name not in BUILDERS:
            raise EvidenceUnavailable("That application section is unavailable.")
        summary = build_context(ctx.df, ctx.analysis, ctx.change,
                                ctx.assumptions, sections=[name])[name]
        if isinstance(summary, dict) and str(summary.get("note", "")).startswith("Not available:"):
            raise EvidenceUnavailable("That section is unavailable for the current upload.")
        observed_data = analysis_frame(ctx.df)
        missing_outcomes = (name in {"teams", "financials", "predictions", "recommendations"} and
                            not any(column in observed_data and
                                    pd.to_numeric(observed_data[column], errors="coerce").notna().any()
                                    for column in ("left_voluntarily_12m",
                                                   "unplanned_absence_days_6m",
                                                   "performance_rating")))
        return _result(ctx, operation, args, measure=f"{name} summary", unit="app result",
                       wave=model_wave(ctx.df), values=summary,
                       availability=("partial" if missing_outcomes and name == "teams" else
                                     "unassessable" if missing_outcomes else "available"),
                       missing={"required": "observed business outcomes"} if missing_outcomes else None,
                       rule="Existing agent_context section builder",
                       source={"traps": "Trust", "financials": "Financial Impact",
                               "teams": "Team drill-down", "predictions": "Predictions & Risk"}.get(name, name.title()),
                       caveat="This summary is bounded; retrieve a specific measure or receipt for detailed calculations.")
    raise EvidenceUnavailable("That operation is unavailable.")


def revalidate_result(ctx: AnalystContext, stored: dict) -> bool:
    """Re-execute the owner to check stored chart/deck evidence, not its prose."""
    if not is_current(stored, ctx):
        return False
    try:
        current = execute(ctx, stored["operation"], stored["arguments"])
    except (EvidenceUnavailable, KeyError, TypeError, ValueError):
        return False
    return current["result_id"] == stored.get("result_id")
