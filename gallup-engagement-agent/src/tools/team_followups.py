"""HR and CEO/CFO Ask AI handoff and bounded, selected-team evidence."""

import json
import math
import re

from src.auth import CEO_CFO, HR
from src.tools.agent_context import generate_verified_reply
from src.tools.dashboard import team_watchlist
from src.tools.insights import MIN_TEAM_SIZE, manager_brief, team_scorecard
from src.tools.prediction import TARGETS, team_risk
from src.tools.team_evidence import selected_team_evidence
from src.tools.waves import model_wave


HANDOFF_KEY = "ask_ai_team_handoff"
TEAM_SECTION = "team_drilldown"
TEAM_QUERY_KEY = "engagai_team"
UPLOAD_QUERY_KEY = "engagai_upload"
WAVE_QUERY_KEY = "engagai_wave"
DEPARTMENT_QUERY_KEY = "engagai_department"
# Roles that see the organization-wide Team drill-down and may bind Ask AI to a team.
TEAM_ROLES = frozenset({CEO_CFO, HR})


def start_team_handoff(state, team_id, upload_signature, *, requested_wave=None,
                       filters=None):
    """Carry identifiers only; evidence is rebuilt after navigation."""
    state[HANDOFF_KEY] = {
        "view_id": "team_drilldown.watchlist", "rule_id": "team_evidence",
        "team_id": str(team_id), "selected_entity": str(team_id),
        "filters": dict(filters or {}), "requested_wave": requested_wave,
        "upload_signature": upload_signature,
        "upload_identity": state.get("upload_identity"),
        "role": state.get("role"), "user_id": state.get("user_id")}


def accept_team_link(state, team_id, upload_identity, *, requested_wave=None,
                     filters=None):
    """Accept a page link only for this HR or CEO/CFO session's current upload."""
    if (state.get("authenticated") and state.get("role") in TEAM_ROLES and
            state.get("upload_signature") and state.get("upload_identity") and
            upload_identity == state["upload_identity"] and team_id and
            state.get("uploaded_data") is not None and
            (requested_wave is None or
             str(requested_wave) == str(model_wave(state.get("uploaded_data"))))):
        start_team_handoff(state, team_id, state["upload_signature"],
                           requested_wave=requested_wave, filters=filters)
        return True
    clear_team_handoff(state)
    return False


def clear_team_handoff(state):
    state.pop(HANDOFF_KEY, None)


def current_team_handoff(state):
    """Reject a stale, unauthorized or other-session selection without returning its team ID."""
    handoff = state.get(HANDOFF_KEY)
    if not isinstance(handoff, dict):
        return None
    if (state.get("role") not in TEAM_ROLES or not state.get("authenticated") or
            handoff.get("role") != state.get("role") or
            handoff.get("user_id") != state.get("user_id") or
            not state.get("upload_signature") or
            handoff.get("upload_signature") != state.get("upload_signature") or
            handoff.get("upload_identity") not in {None, state.get("upload_identity")} or
            (handoff.get("requested_wave") is not None and
             (state.get("uploaded_data") is None or
              str(handoff["requested_wave"]) != str(model_wave(state["uploaded_data"])))) or
            not handoff.get("team_id")):
        clear_team_handoff(state)
        return None
    return handoff["team_id"]


def build_team_record(df, analysis, team_id, health_report=None):
    """Recreate the Teams page's selected row and public evidence for this upload."""
    scorecard = team_scorecard(df, analysis)
    if scorecard.empty or team_id not in scorecard["team_id"].values:
        return {"status": "unavailable", "message": "This team has no reportable Team drill-down result in the current upload."}

    risk_results = {}
    for outcome, (column, _) in TARGETS.items():
        if column in df.columns:
            try:
                risk_results[outcome] = team_risk(df, outcome, health_report=health_report)
            except ValueError:
                risk_results[outcome] = None
    watch = team_watchlist(scorecard, risk_results)
    row = watch.loc[watch["team_id"].eq(team_id)].iloc[0]
    facts = selected_team_evidence(df, scorecard, row, risk_results)
    if not facts["reportable"]:
        return {"status": "unavailable", "message": facts["message"]}
    if not facts.get("consistent", True):
        return {"status": "inconsistent", "team_id": team_id,
                "message": facts["message"] + " Review the current Team drill-down view."}

    evidence = {TEAM_SECTION: {
        "team": team_id,
        "respondents_in_priority_model_wave": int(row["employees"]),
        "minimum_reportable_respondents": MIN_TEAM_SIZE,
        "priority_model_wave": facts["priority_wave"],
        "risk_survey_wave": facts["risk_wave"] or "Unavailable: no useful risk model",
        "priority_status": facts["priority_text"],
        "focus_comparison": facts["focus_line"],
        "observed_outcome_comparisons": facts["outcomes"],
        "needs_attention_status": facts["risk_text"],
        "unavailable_evidence": facts["unavailable"],
        "next_evidence_to_verify": (
            "Check the unavailable comparisons in Data and Trust, then return to Team drill-down."
            if facts["unavailable"] else
            "Review the displayed comparisons in Team drill-down and model checks in Trust."),
        "interpretation_limit": "Observed associations and modeled risk signals are not proof of cause and effect.",
    }}
    # Use the same focus and project-written practices that Manager Coach uses.
    # The brief is rebuilt from this authorized, reportable upload, not carried
    # through the navigation link or retrieved from another conversation.
    brief = manager_brief(df, team_id, analysis=analysis)
    for name, value in (("team_q12_average", brief["q12_average"]),
                        ("company_q12_average", brief["company_q12_average"])):
        evidence[TEAM_SECTION][name] = value if math.isfinite(float(value)) else "Unavailable"
    evidence[TEAM_SECTION]["observed_performance_comparison"] = (
        brief["outcomes"].get("performance") or "Unavailable")
    plan_basis = {
        "focus": brief["focus"],
        "selection_rule": "Largest team shortfall versus the company among eligible Q12 items in the model survey",
        "suggested_actions": brief["actions"],
        "conversation_questions": brief["questions"],
        "planning_window_days": 30,
        "source": "EngagAI project-written action library and verified Manager Coach brief; not externally prescribed tactics",
        "decision_limit": "These are practices to discuss and test, not proven remedies for this team.",
    }
    return {"status": "ready", "team_id": team_id, "evidence": evidence,
            "plan_basis": plan_basis}


def _outside_scope(question, team_id):
    text = question.lower()
    other_ids = [value for value in re.findall(r"\b[a-z]+\d{3,}\b", question, re.I)
                 if value.casefold() != str(team_id).casefold()]
    if other_ids or re.search(r"\b(?:other|all|another) teams?\b|\bcompare\b.{0,30}\bteams?\b", text):
        return "This record covers only the selected team. Review Team drill-down for other teams."
    if re.search(r"\b(?:individual|employee-level|specific employee|who will leave)\b", text):
        return "This record cannot support individual-employee conclusions. Review Team drill-down for reportable team results."
    if re.search(r"\b(?:cost|dollars?|savings|profit|roi|financial impact)\b", text):
        return "This record does not include financial estimates. Review Financial Impact for modeled costs."
    if re.search(r"\b(?:performance|productivity|statistical driver)\b", text):
        return "This record does not establish a performance or productivity finding. Review Outcomes for tested associations."
    if re.search(r"\b(?:forecast|predicted leavers|future turnover)\b", text):
        return "This record does not provide a forecast. Review Predictions & Risk for tested outlooks."
    if re.search(r"\b(?:previous wave|last wave|since the last|over time|trend)\b", text):
        return "This record does not compare team membership across waves. Review Teams that moved for change over time."
    if re.search(r"\b(?:strategy|companywide|company-wide|rank all|top teams)\b", text):
        return "This record does not provide a unified team ranking. Review Strategy for its separate prioritization."
    return None


def _team_claim_issues(answer, team_id, facts, plan_basis=None, allow_plan_reference=False):
    """Screen extra team-specific overclaims within the shared one-retry verifier."""
    text = answer.lower()
    issues = []
    if any(value.casefold() != str(team_id).casefold()
           for value in re.findall(r"\b[a-z]+\d{3,}\b", answer, re.I)):
        issues.append("another team identifier")
    if re.search(r"\b(?:most important|strongest|primary|main)\s+(?:signal|driver|factor)\b|"
                 r"\b(?:single|one)\s+(?:signal|factor)\s+(?:establishes|proves|determines)\s+priority\b", text):
        issues.append("unsupported signal importance")
    if re.search(r"\bguaranteed outcome\b", text):
        issues.append("unsupported plan or outcome")
    if re.search(r"\b(?:would you like me to|shall i|i can also)\b", text):
        issues.append("untracked follow-up offer")
    if plan_basis is None and not allow_plan_reference and re.search(
            r"\b(?:action plan|30.day plan)\b", text):
        issues.append("unsupported plan or outcome")
    if plan_basis is not None:
        focus = plan_basis["focus"]
        if any(item.upper() not in (focus["item"].upper(), "Q12") for item in
               re.findall(r"\bQ\d{2}\b", answer, re.I)):
            issues.append("different Q12 planning focus")
        if re.search(r"\bgallup\s+(?:recommends|prescribes|requires|proves)\b", text):
            issues.append("incorrect practice provenance")
    priority_status = facts["priority_status"]
    if not priority_status.startswith("Priority: Yes") and re.search(
            r"\b(?:is|was|as|a)\s+(?:a\s+)?priority\s+(?:team|flag)\b|"
            r"\bpriority\s+(?:flag\s+)?(?:applies|is\s+met)\b", text):
        issues.append("incorrect Priority status")
    attention_status = facts["needs_attention_status"]
    if attention_status.startswith("Needs attention: No") and re.search(
            r"\b(?:needs|requires)\s+attention\b|\bflagged\s+for\s+attention\b", text):
        issues.append("incorrect Needs attention status")
    return issues


TEAM_SYSTEM_PROMPT = """You help HR or executive leaders understand one selected team's verified evidence and, when
manager_coach evidence is supplied, draft a tentative plan for the stated goal. Answer conversationally,
normally in short prose rather than a report or long list. Use only the supplied evidence.
Priority requires
both the focus condition and worse observed turnover or absence; a risk band separately explains
Needs attention. A risk-only Needs attention flag has no observed-outcome justification for
Priority; do not merge the two rules. Do not invent a signal ranking, a team ranking, a cause,
an individual-employee conclusion, or a promised outcome. For a plan, use the same primary focus
and project-curated practices in manager_coach as Manager Coach. State the focus label and item,
identify the practices as project-curated suggestions, and invite the team to discuss and confirm
the direction before adopting it. You may suggest a small adaptation but cannot claim it is proven
to work, contradict the shared focus, or portray it as externally prescribed. Include an owner, a
follow-up, and an observable measure as proposals, without fabricating a verified result.
If the stated outcome goal lacks a tested association for this focus, say so and present
the draft as a diagnostic engagement practice, not an outcome intervention.
Do not make independent follow-up offers; the app adds only offers it can track.
If evidence is missing or inconsistent,
say what cannot be established. The model wave for Priority can differ from the risk survey wave.
For questions beyond this record, say the evidence is insufficient and name the relevant app view.
Previously displayed wording in a follow-up question is a reference, not evidence:
recheck it against VERIFIED_EVIDENCE and correct it when necessary. Do not repeat
user-supplied figures as verified results. Never mention another team."""


def team_q12_answer(record, *, include_performance_limit=False):
    """Use the current reportable scorecard results, not model-generated numbers."""
    facts = record["evidence"][TEAM_SECTION]
    team = facts["team_q12_average"]
    company = facts["company_q12_average"]
    score = (f"Its average Q12 score is {team:.2f}, compared with {company:.2f} "
             f"for the company in {facts['priority_model_wave']}. "
             if isinstance(team, (int, float)) and isinstance(company, (int, float))
             else "The average Q12 comparison is unavailable. ")
    if include_performance_limit:
        performance = facts["observed_performance_comparison"]
        limit = (f"The observed performance rating is {performance['team']} for this team "
                 f"and {performance['company']} for the company. This descriptive comparison "
                 "does not establish a cause or a tested team-level relationship. "
                 if isinstance(performance, dict) else
                 "This record has no reportable team performance finding; review Outcomes "
                 "for tested organization-level associations. ")
    else:
        limit = ""
    return limit + score + facts["focus_comparison"] + " These comparisons do not establish a cause."


def team_flag_summary(record):
    facts = record["evidence"][TEAM_SECTION]
    risk_wave = facts["risk_survey_wave"]
    risk_intro = (f"Separately, for {risk_wave}, " if not risk_wave.startswith("Unavailable")
                  else "Separately, the risk model is unavailable; ")
    return (f"For {facts['priority_model_wave']}, {facts['priority_status']} "
            f"{facts['focus_comparison']} "
            + " ".join(facts["observed_outcome_comparisons"]) + " "
            + risk_intro + f"{facts['needs_attention_status']} "
            "Observed comparisons and modeled risk do not prove a cause.")


def coach_draft(record, goal="improving team engagement"):
    """Safe deterministic draft from the exact project-written Coach basis."""
    basis = record["plan_basis"]
    focus = basis["focus"]
    actions = basis["suggested_actions"][:2]
    practices = " ".join(f"A manager could try: {action}" for action in actions)
    outcome = {"reducing voluntary turnover": "turnover",
               "reducing unplanned absence": "absence",
               "improving performance": "performance"}.get(goal)
    if outcome:
        linked = any(outcome in str(label).casefold()
                     for label in focus.get("linked_outcomes", ()))
        outcome_limit = ("An organization-level association exists, but does not establish "
                         "an effect for this team. " if linked else
                         "This brief does not establish a tested link to that outcome. ")
    else:
        outcome_limit = ""
    return (f"Deterministic Coach-based draft for {goal}: discuss {focus['label']} "
            f"({focus['item']}) with the team. Manager Coach selected this focus from "
            "the reportable team-company Q12 comparison. The following project-written "
            f"practices are suggestions, not proven remedies for this team. {practices} "
            f"The manager should confirm the direction with the team, assign an owner, "
            f"and review team feedback at a follow-up within {basis['planning_window_days']} days. "
            + outcome_limit + "No outcome improvement is guaranteed.")


def safe_team_fallback(record, prepared):
    """Useful verified response after a rejected or unavailable model answer."""
    if prepared.get("kind") == "plan":
        answer = coach_draft(record, prepared.get("goal") or "improving team engagement")
        if prepared.get("default_goal"):
            answer = ("No goal was specified, so this starts with team engagement; "
                      "you can refine it toward another goal. " + answer)
        sections = [TEAM_SECTION, "manager_coach"]
        evidence = {**record["evidence"], "manager_coach": record["plan_basis"]}
    elif prepared.get("goal") == "improving team engagement":
        answer = team_q12_answer(record) + " Review Team drill-down for the full comparisons."
        sections = [TEAM_SECTION]
        evidence = record["evidence"]
    else:
        answer = team_flag_summary(record) + " Review Team drill-down for the supporting comparisons."
        sections = [TEAM_SECTION]
        evidence = record["evidence"]
    return {"answer": answer, "sections": sections, "evidence": evidence,
            "blocked": True, "fallback": True}


def generate_team_answer(question, evidence):
    """Use the existing Azure client and bounded retry helper; no broader fact sheet."""
    from src.agent import AZURE_DEPLOYMENT, call_with_retry, get_azure_client

    request = {
        "model": AZURE_DEPLOYMENT,
        "messages": [
            {"role": "system", "content": TEAM_SYSTEM_PROMPT},
            {"role": "user", "content": "USER QUESTION:\n" + question +
             "\n\nVERIFIED_EVIDENCE:\n" + json.dumps(evidence, default=str) +
             "\n\nAnswer only from VERIFIED_EVIDENCE."},
        ],
        "max_completion_tokens": 4000,
        "reasoning_effort": "low",
    }
    _, answer = call_with_retry(get_azure_client(), request, max_retries=1)
    return {"answer": answer, "evidence": evidence, "sections": [TEAM_SECTION]}


def answer_team_question(question, record, generate=generate_team_answer,
                         *, kind=None, goal=None, reference_kind=None,
                         default_goal=False):
    """Return a safe response or verify one generated answer with one correction."""
    if record["status"] != "ready":
        return {"answer": record["message"], "sections": [], "evidence": {}, "blocked": True}
    evidence = record["evidence"]
    facts = evidence[TEAM_SECTION]
    kind = kind or ("plan" if re.search(r"\b(?:plan|planning)\b", question, re.I)
                    else "explain")
    outside = _outside_scope(question, record["team_id"])
    planning_context = kind == "plan" or (kind == "followup" and reference_kind == "plan")
    if kind == "offer":
        return {"answer": team_flag_summary(record), "sections": [TEAM_SECTION],
                "evidence": evidence, "blocked": True}
    if outside and "performance or productivity" in outside and not planning_context:
        return {"answer": team_q12_answer(record, include_performance_limit=True),
                "sections": [TEAM_SECTION], "evidence": evidence, "blocked": True}
    if outside and not (planning_context and "performance or productivity" in outside):
        return {"answer": outside, "sections": [TEAM_SECTION],
                "evidence": evidence, "blocked": True}
    if kind == "plan":
        if not goal:
            return {"answer": "What goal should this team plan address?", "sections": [],
                    "evidence": {}, "blocked": True}
        basis = record["plan_basis"]
        outcome_term = {
            "reducing voluntary turnover": "turnover",
            "reducing unplanned absence": "absence",
            "improving performance": "performance",
        }.get(goal)
        linked = bool(outcome_term and any(
            outcome_term in label.casefold()
            for label in basis["focus"]["linked_outcomes"]))
        goal_limit = (
            "The focus has a tested organization-level association with this outcome; "
            "that does not prove this team's actions will change it."
            if linked else
            "The current brief does not establish a tested link between this focus "
            "and the stated outcome; frame this as a diagnostic engagement draft."
            if outcome_term else
            "The focus comes from this team's Q12 comparison, not a causal test."
        )
        evidence = {**evidence, "manager_coach": {
            "goal": goal, **basis,
            "goal_evidence_limit": goal_limit,
        }}
        question = (f"Draft a tentative team plan for {goal}. {question} "
                    "Keep the shared Manager Coach focus, explain why it is a candidate, "
                    "and distinguish proposed practices from proven effects.")
        result = generate_verified_reply(
            question, lambda prompt: generate(prompt, evidence),
            [TEAM_SECTION, "manager_coach"], evidence,
            extra_checks=lambda answer: _team_claim_issues(
                answer, record["team_id"], facts, basis),
        )
        lead = ("No goal was specified, so this is a starting engagement draft "
                "that you can refine toward another goal. " if default_goal else "")
        result["answer"] = (lead + f"Draft for {goal}, grounded in Manager Coach's current "
                            f"{basis['focus']['label']} ({basis['focus']['item']}) focus and "
                            "project-written practices. Confirm the direction with the team; "
                            "the action is not proven to change outcomes. " + result["answer"])
        return result
    if kind == "signal" and goal:
        if goal == "understanding the Team drill-down Priority rule":
            answer = (f"For this team's Priority status, no single signal decides it. "
                      f"{facts['priority_status']} The rule combines the focus condition "
                      "with a worse observed turnover or absence comparison. Modeled risk "
                      "is separate from that rule.")
            return {"answer": answer, "sections": [TEAM_SECTION],
                    "evidence": evidence, "blocked": True}
        if goal == "understanding the Team drill-down Needs attention flag":
            answer = (f"For Needs attention, {facts['needs_attention_status']} "
                      "Priority and a useful High/Elevated risk band are separate ways "
                      "the flag can apply; this record does not rank them as causes.")
            return {"answer": answer, "sections": [TEAM_SECTION],
                    "evidence": evidence, "blocked": True}
        focus = record["plan_basis"]["focus"]
        goal_limit = ("" if goal == "improving team engagement" else
                      f" This record does not establish that changing it will achieve {goal}.")
        answer = (f"For {goal}, Manager Coach's current planning focus is "
                  f"{focus['label']} ({focus['item']}), chosen from this team's "
                  "reportable Q12 comparison with the company. That is a focus to discuss "
                  "with the team, not a proven single cause or a ranking of which action "
                  "will work. The Team drill-down Priority flag separately requires both "
                  "its focus condition and a worse observed outcome; modeled risk is a "
                  "different signal." + goal_limit)
        return {"answer": answer, "sections": [TEAM_SECTION, "manager_coach"],
                "evidence": {**evidence, "manager_coach": record["plan_basis"]},
                "blocked": True}
    if kind == "followup" and reference_kind in ("plan", "signal"):
        evidence = {**evidence, "manager_coach": record["plan_basis"]}
        question += (" Explain the previous planning focus from the current "
                     "comparison and curated basis; do not draft a different plan.")
        return generate_verified_reply(
            question, lambda prompt: generate(prompt, evidence),
            [TEAM_SECTION, "manager_coach"], evidence,
            extra_checks=lambda answer: _team_claim_issues(
                answer, record["team_id"], facts,
                allow_plan_reference=reference_kind == "plan"),
        )
    if ("priority" in question.lower() and
            "cannot be assessed" in facts["priority_status"].lower()):
        missing = ", ".join(facts["unavailable_evidence"])
        return {"answer": facts["priority_status"] +
                (f" Missing: {missing}." if missing else "") +
                " Review Team drill-down for the current evidence.",
                "sections": [TEAM_SECTION], "evidence": evidence, "blocked": True}
    if kind == "explain" and re.search(r"\b(?:q12|engagement|engaged)\b", question, re.I):
        return {"answer": team_q12_answer(record), "sections": [TEAM_SECTION],
                "evidence": evidence, "blocked": True}
    if re.search(r"\b(?:which|what)\s+(?:signal|factor)\s+(?:matters most|is most important)\b", question.lower()):
        return {"answer": "This record does not rank the importance of individual signals. "
                "Priority requires both the focus condition and a worse observed outcome. "
                "Review their comparisons in Team drill-down.",
                "sections": [TEAM_SECTION], "evidence": evidence, "blocked": True}
    return generate_verified_reply(
        question, lambda prompt: generate(prompt, evidence), [TEAM_SECTION], evidence,
        extra_checks=lambda answer: _team_claim_issues(answer, record["team_id"], facts),
    )
