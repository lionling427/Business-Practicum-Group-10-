"""Identity and verdict metadata for results made by existing calculation owners.

This module deliberately performs no business calculations. A rule version changes
when the meaning of an existing owner changes, not when its presentation changes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


CONTRACT_VERSION = 1
RULE_VERSIONS = {
    "metrics": 1, "series": 1, "overview_tiles": 1, "overview_scorecard": 1,
    "q12_items": 1, "team_evidence": 1,
    "rank_teams.strategy": 1, "rank_teams.priority": 1,
    "rank_teams.watchlist": 1, "rank_teams.productivity": 1,
    "rank_teams.heatmap": 1,
    "financial_receipt": 1, "financial_scenario": 1, "scenario": 1,
    "coach_basis": 2, "recommendation_levers": 1, "findings": 1,
    "change": 1, "forecast": 1, "group_risk": 1, "strengths": 1,
    "strengths_pilot": 1,
    "data_health": 1, "audit_summary": 1, "analytical_traps": 1,
    "methodology": 1, "section": 1,
}
AVAILABILITY = frozenset({"available", "partial", "zero_matches", "unassessable",
                          "blocked", "suppressed"})
ISSUE_CODES = frozenset({"evidence_unavailable", "insufficient_population",
                         "unsupported_operation", "invalid_request", "provider_failure",
                         "unexpected_failure", "verification_failure", "result_limit",
                         "unsupported_visual", "stale_artifact", "artifact_limit",
                         "interaction_limit"})


@dataclass(frozen=True)
class RuleDefinition:
    rule_id: str
    version: int
    owner: str


def rule_for(operation: str, arguments: dict | None = None) -> RuleDefinition:
    """Name the existing owner without reimplementing its formula."""
    arguments = arguments or {}
    rule_id = (f"rank_teams.{arguments.get('basis', 'strategy')}"
               if operation == "rank_teams" else operation)
    if rule_id not in RULE_VERSIONS:
        raise ValueError("Unknown analytical rule")
    return RuleDefinition(rule_id, RULE_VERSIONS[rule_id], "src.tools")


def _stable(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, allow_nan=False)


def binding_for(ctx: Any, rule: RuleDefinition, *, wave: Any = None,
                assumptions: dict | None = None, model_state: Any = None,
                reportability: Any = None, source_identity: Any = None) -> dict:
    """Explicitly bind a result to the authorized inputs that produced it."""
    payload = {
        "contract_version": CONTRACT_VERSION,
        "rule_id": rule.rule_id,
        "rule_version": rule.version,
        "user_id": ctx.user_id,
        "role": ctx.role,
        "upload_signature": ctx.upload_signature,
        "scope_signature": ctx.scope_signature,
        "selected_team": ctx.selected_team,
        "wave": wave,
        "reportability": reportability,
        "model_state": model_state,
        "assumptions": assumptions or {},
        "source_identity": source_identity,
    }
    payload["binding_id"] = hashlib.sha256(_stable(payload).encode()).hexdigest()[:20]
    return payload


def result_id(binding: dict, operation: str, arguments: dict, content: dict) -> str:
    return hashlib.sha256(_stable([binding, operation, arguments, content]).encode()).hexdigest()[:20]


def scenario_comparison_binding(ctx: Any, wave: Any) -> str:
    """Keep saved scenario comparisons within one authorized input and rule version."""
    return binding_for(ctx, rule_for("scenario"), wave=wave,
                       assumptions=asdict(ctx.assumptions))["binding_id"]


def is_current(result: dict, ctx: Any) -> bool:
    """Recheck a stored reference before display or export."""
    bound = result.get("binding") or {}
    rule_id = result.get("rule_id")
    if (rule_id not in RULE_VERSIONS or
            result.get("rule_version") != RULE_VERSIONS[rule_id]):
        return False
    for name in ("user_id", "role", "upload_signature", "scope_signature", "selected_team"):
        if bound.get(name) != getattr(ctx, name, None):
            return False
    if bound.get("source_identity") is not None and bound["source_identity"] != getattr(ctx, "strengths_signature", None):
        return False
    assumptions = bound.get("assumptions") or {}
    if assumptions:
        current = ctx.assumptions
        expected = {"salary": current.avg_salary,
                    "replacement_pct": current.replacement_cost_pct,
                    "day_cost": current.day_cost,
                    "rating_point_value": current.value_per_rating_point,
                    "currency": current.currency,
                    "workdays_per_year": assumptions.get("workdays_per_year"),
                    "headcount": current.headcount or assumptions.get("headcount"),
                    "survey_sample": assumptions.get("survey_sample"),
                    "headcount_scale": assumptions.get("headcount_scale")}
        if any(expected.get(key) != value for key, value in assumptions.items()):
            return False
    return True


def verdict(availability: str, *, ranking_basis: str | None = None,
            rule_id: str | None = None) -> str:
    """App-owned wording for decision states; the model does not choose them."""
    if availability not in AVAILABILITY:
        raise ValueError("Unknown availability state")
    if availability == "zero_matches":
        if rule_id == "financial_scenario":
            return "No factor has a positive modeled yearly value under the current assumptions."
        return "This assessable rule has no matching teams in the current scope."
    if availability == "unassessable":
        return "This rule cannot be assessed with the available evidence."
    if availability == "blocked":
        return "This analysis is blocked by its data or model checks."
    if availability == "suppressed":
        return "This reporting cell is below the minimum size."
    if ranking_basis == "q12_descriptive":
        return "These teams are ordered by descriptive Q12 scores, not outcome-based urgency."
    return ""
