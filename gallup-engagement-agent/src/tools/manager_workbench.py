"""Manager Ask AI and custom Board deck for one authorized, reportable team.

Everything here is a thin layer over the existing analyst machinery: results come
from ``analyst_catalog.execute`` (which checks role, team and reportability at every
call), artifacts and decks from ``analyst_artifacts``, and the AI loop from
``analyst_runtime``. No second calculation engine is introduced.
"""

from __future__ import annotations

import os
import re

from src.auth import ALL_MY_TEAMS, MANAGER, authorized_teams
from src.tools.agent_dialogue import conversation_binding, remember_turn
from src.tools.analyst_artifacts import create_artifact, remember_result, workspace
from src.tools.analyst_catalog import AnalystContext, EvidenceUnavailable, execute, revalidate_result
from src.tools.financial import Assumptions
from src.tools.insights import ITEM_LABELS, analysis_frame
from src.tools.result_contract import CONTRACT_VERSION, RULE_VERSIONS
from src.tools.waves import latest_wave, model_wave, wave_label


USABLE = {"available", "partial"}


# PROCESS 1 – AUTHORIZED TEAM AND CONTEXT

def manager_team_options(state) -> tuple[str, ...]:
    """Teams this signed-in Manager may open now: owned in the current upload,
    granted at sign-in, and inside the sidebar scope. Never wider than that."""
    if not state.get("authenticated") or state.get("role") != MANAGER:
        return ()
    df, manager_id = state.get("uploaded_data"), state.get("manager_id")
    if df is None or not manager_id:
        return ()
    allowed = set(authorized_teams(df, manager_id)) & {
        str(team).strip().upper() for team in (state.get("authorized_team_ids") or ())}
    selection = state.get("selected_manager_scope")
    if selection and selection != ALL_MY_TEAMS:
        allowed &= {str(selection).strip().upper()}
    return tuple(sorted(allowed))


def resolve_manager_team(state, requested=None):
    """The requested team only when authorized; otherwise the sole authorized team."""
    options = manager_team_options(state)
    if requested is not None:
        team = str(requested).strip().upper()
        return team if team in options else None
    return options[0] if len(options) == 1 else None


def manager_context(state, team) -> AnalystContext:
    if team is None or team not in manager_team_options(state):
        raise EvidenceUnavailable("Choose one of your authorized teams.")
    df = state["uploaded_data"]
    return AnalystContext(
        df=df, analysis=state.get("uploaded_analysis"), change=state.get("change_analysis"),
        assumptions=state.get("assumptions") or Assumptions(headcount=len(analysis_frame(df))),
        user_id=state.get("user_id", ""), role=MANAGER,
        upload_signature=state.get("upload_signature", ""),
        scope_signature=state.get("scope_signature", ""),
        manager_id=state.get("manager_id"), selected_team=team,
        health_report=state.get("health_report"))


def manager_binding(state, team):
    """Account, upload content, scope, team, survey/model wave, assumptions, rules."""
    df = state.get("uploaded_data")
    base = conversation_binding(
        state, team_id=team,
        priority_wave=latest_wave(df) if df is not None else None,
        risk_wave=model_wave(df) if df is not None else None)
    return (*base, repr(state.get("assumptions")),
            (CONTRACT_VERSION, tuple(sorted(RULE_VERSIONS.items()))))


# PROCESS 2 – VERIFIED TEAM CHARTS FOR THE DECK

PRESETS = {
    "q12_items": {"label": "Q12 by question (latest survey)", "operation": "q12_items",
                  "arguments": {"rank_by": "item_order"}, "kind": "chart",
                  "chart": {"chart_type": "bar", "x": "item", "y": "score"}},
    "q12_trend": {"label": "Q12 average by survey wave", "operation": "series",
                  "arguments": {"measure": "q12_average", "group_by": "wave"}, "kind": "chart",
                  "chart": {"chart_type": "line", "x": "wave", "y": "value"}},
    "engaged_trend": {"label": "Engaged share by survey wave", "operation": "series",
                      "arguments": {"measure": "engaged_share", "group_by": "wave"}, "kind": "chart",
                      "chart": {"chart_type": "line", "x": "wave", "y": "value"}},
    "change": {"label": "Change since the previous survey", "operation": "change",
               "arguments": {}, "kind": "table"},
    "forecast": {"label": "Next-survey engagement forecast", "operation": "forecast",
                 "arguments": {"group": "team_id"}, "kind": "finding"},
    "coach_basis": {"label": "Act coaching focus and suggested practices",
                    "operation": "coach_basis", "arguments": {}, "kind": "finding"},
}


def unavailable_text(result):
    reason = (result.get("values") or {}).get("reason") or ""
    return " ".join(part for part in (result.get("verdict"), reason, result.get("caveat")) if part)


def preset_arguments(key, team):
    arguments = dict(PRESETS[key]["arguments"])
    if key == "forecast":
        arguments["value"] = team
    return arguments


def add_preset(thread, ctx, key, title=None):
    """Retrieve a current team result through the catalog and pin it as an artifact."""
    if key not in PRESETS:
        raise EvidenceUnavailable("That chart is not available.")
    preset = PRESETS[key]
    result = execute(ctx, preset["operation"], preset_arguments(key, ctx.selected_team))
    if result["availability"] not in USABLE:
        raise EvidenceUnavailable(unavailable_text(result) or "This result is unavailable.")
    remember_result(thread, result)
    return create_artifact(thread, kind=preset["kind"], result_id=result["result_id"],
                           title=title or preset["label"],
                           **preset.get("chart", {}))


def slide_status(thread, ctx):
    """Per-slide state; anything but current/update_available blocks preview and export."""
    book = workspace(thread)
    deck = book["decks"].get(book["active_deck"])
    rows = []
    for number, slide in enumerate((deck or {}).get("slides", []), 1):
        artifact = book["artifacts"].get(slide["artifact_id"])
        pinned = (artifact or {}).get("versions", {}).get(slide.get("version_id"))
        result = book["results"].get(pinned["result_id"]) if pinned else None
        if result is None:
            status = "missing"
        elif ctx is None or not revalidate_result(ctx, result):
            status = "stale"
        elif artifact["version_id"] != slide["version_id"]:
            status = "update_available"
        else:
            status = "current"
        rows.append({"number": number, "title": slide["title"], "status": status,
                     "version": (pinned or {}).get("version"),
                     "latest_version": len((artifact or {}).get("versions", {})) or None})
    return rows


def exportable(statuses):
    return bool(statuses) and all(row["status"] in {"current", "update_available"} for row in statuses)


# PROCESS 3 – TEAM QUESTIONS

EXAMPLES = [
    "What are our lowest-scoring Q12 questions?",
    "What changed since the last survey?",
    "What does the engagement forecast say?",
    "Draft a plan for our Act focus",
    "What was our observed turnover?",
]
OUT_OF_SCOPE = re.compile(
    r"\b(company|organi[sz]ation|org-wide|department|other teams?|all teams|every team|"
    r"other managers?|benchmark|individual|employee [a-z]*\d+|by name)\b", re.I)
TEAM_ID = re.compile(r"\bT\d{3,}\b", re.I)
OUT_OF_SCOPE_TEXT = ("That is outside your Manager view. I can only use reportable results for "
                     "your selected team in this upload, with no company, department, other-team "
                     "or individual results. Ask about your team's Q12 questions, change, "
                     "engagement forecast, observed outcomes or the Act coaching focus.")


def route_question(question, team):
    """Map a question to one catalog operation for answers without the AI provider."""
    text = str(question).casefold()
    if any(t.upper() != str(team).upper() for t in TEAM_ID.findall(question)) or OUT_OF_SCOPE.search(text):
        return "out_of_scope", {}
    if re.search(r"\b(priority|needs attention|risk band|turnover risk|absence risk|at risk|flag)", text):
        return "team_evidence", {}
    if re.search(r"\b(forecast|predict\w*|next survey|next wave|projection)\b", text):
        return "forecast", {"group": "team_id", "value": team}
    if re.search(r"\b(turnover|attrition|leav\w*|quit\w*|resign\w*)\b", text):
        return "metrics", {"measure": "voluntary_turnover", "wave": "model"}
    if re.search(r"\b(absence|absent|sick)\b", text):
        return "metrics", {"measure": "unplanned_absence", "wave": "model"}
    if re.search(r"\b(performance|rating)\b", text):
        return "metrics", {"measure": "performance_rating", "wave": "model"}
    if re.search(r"\b(plan|action|coach\w*|improve|what should|next steps?|practices?|focus|do about)\b", text):
        return "coach_basis", {}
    if re.search(r"\b(chang\w*|moved|declin\w*|drop\w*|fell|rose|improved|since|previous|last survey)\b", text):
        return "change", {}
    if re.search(r"\b(trend|over time|history|waves|each survey)\b", text):
        return "series", {"measure": "q12_average", "group_by": "wave"}
    if re.search(r"\b(engaged|percent engaged|engagement share)\b", text):
        return "metrics", {"measure": "engaged_share"}
    return "q12_items", {"rank_by": "lowest_score", "limit": 5}


def _num(value):
    return f"{float(value):.2f}"


def _wave(value):
    return wave_label(value) if isinstance(value, (int, float)) else str(value)


def describe(result, team):
    """Finding, inference and suggested action, using only the result's own values."""
    if result["availability"] not in USABLE:
        return f"**Unavailable:** {unavailable_text(result)}"
    op, values, rows = result["operation"], result["values"], result["rows"]
    source = f"_Source: {result['source']} · {result['rule']}._"
    if op == "q12_items":
        listed = ", ".join(f"{r['label']} ({r['item']}) {_num(r['score'])}" for r in rows[:3])
        return (f"**Finding (observed):** In {_wave(result['wave'])}, Team {team}'s lowest-scoring "
                f"reportable questions were {listed} ({result['respondents']} respondents).\n\n"
                "**Inference:** Lower scores show where a team conversation could start; they are "
                "descriptive and do not explain why.\n\n"
                "**Suggested action:** Discuss the lowest question with the team and compare it with "
                "the focus on the Act page.\n\n" + source)
    if op == "series":
        listed = ", ".join(f"{_wave(r['wave'])} {_num(r['value'])}" for r in rows)
        return (f"**Finding (observed):** Team {team}'s {result['measure'].replace('_', ' ')} by "
                f"survey: {listed}.\n\n**Inference:** These are descriptive; team membership can "
                "change between surveys.\n\n**Suggested action:** Look at the change view to see "
                "which questions moved.\n\n" + source)
    if op == "change":
        overall = next((r for r in rows if r.get("measure") == "q12_index"), rows[0])
        clear = [r["name"] for r in rows if r.get("clear_change") and r.get("measure") != "q12_index"]
        return (f"**Finding (observed):** From {_wave(values['before'])} to {_wave(values['after'])}, "
                f"Team {team}'s Q12 average went from {_num(overall['before'])} to "
                f"{_num(overall['after'])} ({overall['direction'].lower()}). "
                + (f"Questions with a clear change: {', '.join(clear[:4])}." if clear else
                   "No individual question shows a clear change.")
                + "\n\n**Inference:** Differences without a clear change may be noise, and team "
                "composition can change between surveys.\n\n**Suggested action:** Ask the team what "
                "changed for them before drawing conclusions.\n\n" + source)
    if op == "forecast":
        return (f"**Modeled estimate (not observed):** The backtested forecast for Team {team} in "
                f"{_wave(values['next_wave'])} is {_num(values['forecast'])} (range "
                f"{_num(values['low'])} to {_num(values['high'])}), using the {values['method']} method."
                "\n\n**Inference:** A forecast is an estimate with uncertainty, not a guarantee or an "
                "individual prediction.\n\n**Suggested action:** Recheck the team's Q12 average when "
                "the next survey arrives.\n\n" + source)
    if op == "metrics":
        measure = result["measure"].replace("_", " ")
        return (f"**Finding (observed):** Team {team}'s {measure} in {_wave(result['wave'])} was "
                f"{_num(values['value'])} {result['unit']} ({result['respondents']} respondents).\n\n"
                "**Inference:** This is a descriptive measure, not a tested cause.\n\n"
                "**Suggested action:** Read it alongside the Act focus and discuss it with the team."
                "\n\n" + source)
    if op == "coach_basis":
        focus = values["focus"]
        actions = "\n".join(f"- {action}" for action in values["actions"][:3])
        ask = values["questions"][0] if values.get("questions") else ""
        return (f"**Finding (observed):** The Act focus for Team {team} is {focus['label']} "
                f"({focus['item']}), the team's lowest reportable question in "
                f"{values['survey_wave']} at {_num(focus['team'])}.\n\n"
                "**Inference:** A low score is a starting point for discussion, not a proven cause "
                "of outcomes.\n\n**Suggested action (draft for the team to review):**\n"
                f"{actions}\n\n" + (f"Ask the team: “{ask}”\n\n" if ask else "")
                + "These are project-curated suggestions; no effect is promised. "
                "Recheck the focus question at the next survey.\n\n" + source)
    return f"Verified result from {result['source']}.\n\n{source}"


def provider_configured():
    from src.agent import load_env_file
    load_env_file()
    return bool(os.getenv("GW_AZURE_OPENAI_KEY"))


def offline_turn(ctx, thread, question):
    """One routed catalog result, described without the AI provider."""
    for key, default in (("turns", []), ("messages", []), ("goal", None), ("failed", None)):
        thread.setdefault(key, default)
    operation, arguments = route_question(question, ctx.selected_team)
    prepared = {"question": str(question)[:750], "kind": "analyst", "goal": thread.get("goal")}
    if operation == "out_of_scope":
        remember_turn(thread, prepared, OUT_OF_SCOPE_TEXT)
        return {"answer": OUT_OF_SCOPE_TEXT, "mode": "verified", "results": [], "artifacts": []}
    if arguments.get("wave") == "model":
        arguments["wave"] = model_wave(ctx.df)
    try:
        result = execute(ctx, operation, arguments)
    except EvidenceUnavailable as exc:
        answer = f"**Unavailable:** {exc}"
        remember_turn(thread, prepared, answer)
        return {"answer": answer, "mode": "verified", "results": [], "artifacts": []}
    remember_result(thread, result)
    answer = describe(result, ctx.selected_team)
    remember_turn(thread, prepared, answer)
    return {"answer": answer, "mode": "verified", "results": [result], "artifacts": []}


def manager_turn(ctx, thread, question, *, client=None):
    """AI analyst when available; otherwise (or if it retrieved nothing) a routed answer."""
    if route_question(question, ctx.selected_team)[0] == "out_of_scope":
        return offline_turn(ctx, thread, question)
    if client is None and not provider_configured():
        return offline_turn(ctx, thread, question)
    from src.tools.analyst_runtime import run_turn
    reply = run_turn(ctx, thread, question, client=client)
    if reply["mode"] == "verified" and not reply["results"] and not thread.get("pending"):
        return offline_turn(ctx, thread, question)
    return reply


def focus_item(ctx):
    """The Act focus item for resources; None when unavailable."""
    try:
        return execute(ctx, "coach_basis", {})["values"]["focus"]["item"]
    except (EvidenceUnavailable, KeyError, TypeError, ValueError):
        return None


def item_label(item):
    return ITEM_LABELS.get(item, item)
