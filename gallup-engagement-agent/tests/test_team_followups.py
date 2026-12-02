"""Offline checks for the HR selected-team Ask AI handoff."""

import json
from unittest.mock import patch

import pandas as pd
import pytest

import src.agent as agent
import src.tools.team_followups as followups
from src.tools.agent_context import UnverifiedAnswerError, public_answer_failure
from src.tools.dashboard import team_watchlist
from src.tools.agent_dialogue import conversation_binding, conversation_for, prepare_turn, remember_turn
from src.tools.insights import manager_brief
from tests.test_insights import _priority_fixture


def _record(team_id="T000", data=None):
    data = _priority_fixture(12, 2) if data is None else data
    with patch.object(followups, "team_risk", return_value=None):
        return followups.build_team_record(data, None, team_id)


def test_handoff_carries_only_identifiers_and_filters():
    state = {"authenticated": True, "role": "HR", "upload_signature": "upload-A"}
    followups.start_team_handoff(state, "T000", "upload-A")
    handoff = state[followups.HANDOFF_KEY]
    assert handoff["team_id"] == "T000"
    assert handoff["upload_signature"] == "upload-A"
    assert handoff["view_id"] == "team_drilldown.watchlist"
    assert handoff["rule_id"] == "team_evidence"
    assert "evidence" not in handoff and "values" not in handoff
    assert followups.current_team_handoff(state) == "T000"


def test_team_link_accepts_only_current_hr_upload():
    state = {"authenticated": True, "role": "HR", "upload_signature": "upload-A",
             "upload_identity": "session-upload-A", "uploaded_data": _priority_fixture(12, 2)}
    assert followups.accept_team_link(state, "T000", "session-upload-A")
    assert followups.current_team_handoff(state) == "T000"
    assert state[followups.HANDOFF_KEY]["team_id"] == "T000"

    for change in ({"upload_identity": "session-upload-B"}, {"role": "MANAGER"},
                   {"authenticated": False}, {"upload_signature": None}):
        candidate = dict(state)
        candidate.update(change)
        assert not followups.accept_team_link(candidate, "T000", "session-upload-A")
        assert followups.HANDOFF_KEY not in candidate


def test_handoff_clears_on_upload_role_or_session_change():
    for change in ({"upload_signature": "upload-B"}, {"role": "MANAGER"},
                   {"authenticated": False}):
        state = {"authenticated": True, "role": "HR", "upload_signature": "upload-A"}
        followups.start_team_handoff(state, "T000", "upload-A")
        state.update(change)
        assert followups.current_team_handoff(state) is None
        assert followups.HANDOFF_KEY not in state


@pytest.mark.parametrize("role", ["HR", "CEO_CFO"])
def test_team_link_accepts_current_upload_for_hr_and_ceo_cfo(role):
    state = {"authenticated": True, "role": role, "user_id": role.lower(),
             "upload_signature": "upload-A", "upload_identity": "session-upload-A",
             "uploaded_data": _priority_fixture(12, 2)}
    assert followups.accept_team_link(state, "T000", "session-upload-A")
    assert followups.current_team_handoff(state) == "T000"
    assert not followups.accept_team_link(dict(state), "T000", "session-upload-B")


def test_handoff_is_bound_to_the_role_and_user_that_started_it():
    for change in ({"role": "CEO_CFO"}, {"user_id": "someone-else"}):
        state = {"authenticated": True, "role": "HR", "user_id": "hr",
                 "upload_signature": "upload-A"}
        followups.start_team_handoff(state, "T000", "upload-A")
        state.update(change)
        assert followups.current_team_handoff(state) is None
        assert followups.HANDOFF_KEY not in state


def test_ceo_cfo_and_hr_rebuild_identical_team_evidence():
    data = _priority_fixture(12, 2)
    records = {}
    for role in ("HR", "CEO_CFO"):
        state = {"authenticated": True, "role": role, "user_id": role,
                 "upload_signature": "upload-A", "upload_identity": "id-A",
                 "uploaded_data": data}
        assert followups.accept_team_link(state, "T000", "id-A")
        records[role] = _record(followups.current_team_handoff(state), data)
    assert records["HR"]["status"] == "ready"
    assert records["HR"] == records["CEO_CFO"]


def test_rebuild_binds_evidence_to_selected_team_only():
    record = _record()
    assert record["status"] == "ready"
    text = json.dumps(record["evidence"])
    assert "T000" in text and "T001" not in text
    assert "Priority: Yes" in text


def test_risk_only_attention_keeps_priority_separate():
    risks = {"status": "useful", "show_percentages": False,
             "teams": pd.DataFrame([{"team_id": "T002", "risk_band": "High"}])}
    with patch.object(followups, "team_risk",
                      side_effect=lambda df, outcome, health_report=None:
                      risks if outcome == "turnover" else None):
        record = followups.build_team_record(
            _priority_fixture(12, 2).assign(unplanned_absence_days_6m=0), None, "T002")
    facts = record["evidence"][followups.TEAM_SECTION]
    assert "Priority: No" in facts["priority_status"]
    assert "high turnover risk" in facts["needs_attention_status"]
    def generate(prompt, evidence):
        return {"answer": "Needs attention comes from the high turnover risk band, "
                "while Priority does not apply.", "evidence": evidence,
                "sections": [followups.TEAM_SECTION]}
    reply = followups.answer_team_question("Why does this team need attention?",
                                           record, generate=generate)
    assert "risk band" in reply["answer"]


def test_nonreportable_team_cannot_enter_context():
    base = _priority_fixture(12, 0, outcomes=False)
    small = _priority_fixture(1, 0, outcomes=False).assign(team_id="SMALL").head(4)
    record = _record("SMALL", pd.concat([base, small], ignore_index=True))
    assert record["status"] == "unavailable"
    assert "evidence" not in record


def test_missing_outcomes_are_grounded_without_model_call():
    record = _record(data=_priority_fixture(12, 0, outcomes=False))
    assert "cannot be assessed" in json.dumps(record["evidence"])
    def should_not_generate(*_):
        raise AssertionError("provider should not be called")
    reply = followups.answer_team_question("Why is this team Priority?", record,
                                           generate=should_not_generate)
    assert reply["blocked"] and "cannot be assessed" in reply["answer"]
    assert "turnover comparison" in reply["answer"]


def test_conflicting_watchlist_result_is_not_sent_to_model():
    original = team_watchlist
    def inconsistent(scorecard, risk_results):
        watch = original(scorecard, risk_results)
        watch.loc[watch["team_id"].eq("T000"), "priority"] = False
        return watch
    with patch.object(followups, "team_risk", return_value=None), \
         patch.object(followups, "team_watchlist", side_effect=inconsistent):
        record = followups.build_team_record(_priority_fixture(12, 2), None, "T000")
    assert record["status"] == "inconsistent"
    def should_not_generate(*_):
        raise AssertionError("provider should not be called")
    reply = followups.answer_team_question("Why Priority?", record,
                                           generate=should_not_generate)
    assert reply["blocked"] and "cannot be verified" in reply["answer"]
    assert "evidence" not in record


def test_one_corrective_retry_accepts_grounded_followup():
    record = _record()
    prompts = []
    answers = iter(["Team T999 is the main driver.",
                    "Priority requires the focus condition and a worse observed outcome."])
    def generate(prompt, evidence):
        prompts.append(prompt)
        return {"answer": next(answers), "evidence": evidence,
                "sections": [followups.TEAM_SECTION]}
    result = followups.answer_team_question("Why is this team Priority?", record,
                                            generate=generate)
    assert len(prompts) == 2 and "CORRECTION" in prompts[1]
    assert "T999" not in result["answer"]
    assert result["evidence"] == record["evidence"]


def test_second_verification_failure_withholds_generated_text():
    record = _record()
    prompts = []
    def generate(prompt, evidence):
        prompts.append(prompt)
        return {"answer": "Team T999 has 987654 leavers.",
                "evidence": evidence, "sections": [followups.TEAM_SECTION]}
    with pytest.raises(UnverifiedAnswerError) as error:
        followups.answer_team_question("Why Priority?", record, generate=generate)
    assert len(prompts) == 2
    assert "T999" not in public_answer_failure(error.value)
    assert "987654" not in public_answer_failure(error.value)


def test_wrong_priority_status_is_rejected_after_one_retry():
    record = _record("T002", _priority_fixture(12, 2).assign(unplanned_absence_days_6m=0))
    prompts = []
    def generate(prompt, evidence):
        prompts.append(prompt)
        return {"answer": "Team T002 is a Priority team.", "evidence": evidence,
                "sections": [followups.TEAM_SECTION]}
    with pytest.raises(UnverifiedAnswerError):
        followups.answer_team_question("Is this team Priority?", record,
                                       generate=generate)
    assert len(prompts) == 2


def test_provider_failure_keeps_existing_non_technical_fallback():
    record = _record()
    def fail(*_):
        raise TimeoutError("private endpoint")
    with pytest.raises(TimeoutError) as error:
        followups.answer_team_question("How should I read mixed signals?",
                                       record, generate=fail)
    message = public_answer_failure(error.value)
    assert "temporarily unavailable" in message
    assert "endpoint" not in message


def test_out_of_scope_question_names_relevant_view_without_provider():
    record = _record()
    def should_not_generate(*_):
        raise AssertionError("provider should not be called")
    for question, view in [("Compare Team T000 with T001", "Team drill-down"),
                           ("What changed since the last wave?", "Teams that moved"),
                           ("Did this change productivity?", "Outcomes")]:
        result = followups.answer_team_question(question, record,
                                                generate=should_not_generate)
        assert result["blocked"] and view in result["answer"]


def test_missing_signal_importance_is_not_invented():
    record = _record()
    def should_not_generate(*_):
        raise AssertionError("provider should not be called")
    result = followups.answer_team_question("Which signal matters most?", record,
                                            generate=should_not_generate)
    assert result["blocked"] and "does not rank" in result["answer"]


def test_goal_clarified_signal_uses_coach_focus_without_claiming_a_cause():
    record = _record()
    def should_not_generate(*_):
        raise AssertionError("The verified focus does not need a provider call")
    result = followups.answer_team_question(
        "Which signal matters most for improving team engagement?", record,
        generate=should_not_generate, kind="signal", goal="improving team engagement")
    focus = record["plan_basis"]["focus"]
    assert focus["label"] in result["answer"] and focus["item"] in result["answer"]
    assert "not a proven single cause" in result["answer"]
    assert result["blocked"]
    priority = followups.answer_team_question(
        "Which signal matters most for Priority?", record,
        generate=should_not_generate, kind="signal",
        goal="understanding the Team drill-down Priority rule")
    assert "no single signal" in priority["answer"]
    assert "Modeled risk is separate" in priority["answer"]


def test_existing_client_receives_only_selected_team_record():
    evidence = _record()["evidence"]
    seen = {}
    def fake_call(client, request, max_retries):
        seen.update(request=request, max_retries=max_retries)
        return None, "The verified focus and outcome comparisons support Priority."
    with patch.object(agent, "get_azure_client", return_value=object()), \
         patch.object(agent, "call_with_retry", side_effect=fake_call):
        result = followups.generate_team_answer("Why Priority?", evidence)
    prompt = seen["request"]["messages"][1]["content"]
    assert "T000" in prompt and "T001" not in prompt
    assert seen["max_retries"] == 1
    assert result["evidence"] == evidence


def test_plan_uses_the_same_focus_and_curated_actions_as_coach():
    data = _priority_fixture(12, 2)
    record = _record(data=data)
    coach = manager_brief(data, "T000")
    assert record["plan_basis"]["focus"] == coach["focus"]
    assert record["plan_basis"]["suggested_actions"] == coach["actions"]
    assert "project-written" in record["plan_basis"]["source"]


def test_plan_requires_a_goal_and_verifies_the_shared_direction():
    record = _record()
    def should_not_generate(*_):
        raise AssertionError("No goal should not reach the provider")
    missing = followups.answer_team_question("Give me a plan", record,
                                             generate=should_not_generate)
    assert missing["blocked"] and "goal" in missing["answer"]

    focus = record["plan_basis"]["focus"]
    seen = []
    def generate(prompt, evidence):
        seen.append((prompt, evidence))
        return {"answer": (f"For improving team engagement, {focus['label']} "
                f"({focus['item']}) is the current Coach focus, chosen from the team-company "
                "comparison. Discuss that focus with "
                "the team before adopting a draft. A manager could try the project-curated "
                "practice and check team feedback at the follow-up."),
                "evidence": evidence, "sections": [followups.TEAM_SECTION,
                                                   "manager_coach"]}
    result = followups.answer_team_question(
        "Give me a plan for improving team engagement", record, generate=generate,
        kind="plan", goal="improving team engagement")
    assert len(seen) == 1
    assert seen[0][1]["manager_coach"]["focus"] == focus
    assert result["answer"].startswith("Draft for improving team engagement")


def test_plan_cannot_change_the_coach_focus_or_claim_gallup_prescribed_it():
    record = _record()
    prompts = []
    def generate(prompt, evidence):
        prompts.append(prompt)
        return {"answer": "Gallup recommends a different focus and this will fix turnover.",
                "evidence": evidence, "sections": [followups.TEAM_SECTION,
                                                   "manager_coach"]}
    with pytest.raises(UnverifiedAnswerError):
        followups.answer_team_question("Give me a plan", record, generate=generate,
                                       kind="plan", goal="improving team engagement")
    assert len(prompts) == 2


def test_why_after_performance_plan_can_reference_plan_without_new_claims():
    record = _record()
    seen = {}
    def generate(prompt, evidence):
        seen.update(prompt=prompt, evidence=evidence)
        return {"answer": ("The action plan used the current Manager Coach focus "
                "because the reportable team-company Q12 comparison identified it. "
                "The project-curated practice is a suggestion to discuss with the "
                "team, not a proven performance remedy."),
                "evidence": evidence,
                "sections": [followups.TEAM_SECTION, "manager_coach"]}
    result = followups.answer_team_question(
        "Why was that performance action plan suggested?", record,
        generate=generate, kind="followup", reference_kind="plan",
        goal="improving performance")
    assert "action plan" in result["answer"]
    assert seen["evidence"]["manager_coach"]["focus"] == record["plan_basis"]["focus"]
    assert "do not draft a different plan" in seen["prompt"]


def test_outcome_goal_without_tested_link_is_labeled_diagnostic():
    record = _record(data=_priority_fixture(12, 0, outcomes=False))
    seen = {}
    focus = record["plan_basis"]["focus"]
    def generate(prompt, evidence):
        seen.update(evidence)
        return {"answer": (f"{focus['label']} ({focus['item']}) was chosen from the "
                "team-company comparison. This project-curated suggestion is a diagnostic "
                "draft: the manager should discuss it with the team, then check feedback "
                "at a follow-up. It is not a proven turnover remedy."),
                "evidence": evidence, "sections": [followups.TEAM_SECTION,
                                                   "manager_coach"]}
    result = followups.answer_team_question(
        "Give me a plan to reduce turnover", record, generate=generate,
        kind="plan", goal="reducing voluntary turnover")
    assert "does not establish a tested link" in seen["manager_coach"]["goal_evidence_limit"]
    assert "diagnostic" in result["answer"]


def test_problem_question_keeps_observed_and_modeled_status_separate():
    record = _record()
    facts = record["evidence"][followups.TEAM_SECTION]
    def generate(prompt, evidence):
        return {"answer": ("The observed focus comparison and turnover result explain "
                "Priority. Needs attention is a separate status, and neither establishes "
                "why the team responded this way."), "evidence": evidence,
                "sections": [followups.TEAM_SECTION]}
    result = followups.answer_team_question("What's the problem with this team?",
                                           record, generate=generate)
    assert "Priority" in result["answer"]
    assert "Needs attention" in facts["needs_attention_status"]


def test_failing_user_exchange_stays_bound_to_team_and_coach_direction():
    record = _record()
    state = {"user_id": "hr", "role": "HR", "upload_signature": "upload-A",
             "upload_identity": "session-A", "scope_signature": "upload-A:hr:full"}
    chat = conversation_for(state, conversation_binding(
        state, team_id=record["team_id"], priority_wave="wave 4"))
    focus = record["plan_basis"]["focus"]
    prompts = []
    def generate(prompt, evidence):
        prompts.append(prompt)
        if "Draft a tentative team plan" in prompt:
            answer = (f"For engagement, {focus['label']} ({focus['item']}) was chosen "
                      "from the team-company comparison. The manager can discuss the "
                      "project-curated practices with the team, then check feedback "
                      "at a follow-up before confirming the draft.")
        elif "Previously displayed wording" in prompt:
            answer = "The observed focus and outcome comparisons support Priority; modeled risk is separate."
        else:
            answer = "The observed focus and outcome comparisons support Priority; modeled risk is separate."
        return {"answer": answer, "evidence": evidence,
                "sections": list(evidence)}

    problem = prepare_turn("What's the problem with this team?", chat)
    problem_reply = followups.answer_team_question(problem["question"], record,
                                                    generate=generate, kind=problem["kind"])
    remember_turn(chat, problem, problem_reply["answer"])
    why = prepare_turn("Why?", chat)
    assert "observed focus and outcome comparisons" in why["question"]
    why_reply = followups.answer_team_question(why["question"], record,
                                                generate=generate, kind=why["kind"])
    assert "modeled risk is separate" in why_reply["answer"]
    remember_turn(chat, why, why_reply["answer"])

    request = prepare_turn("Give me a plan for this team", chat)
    assert "Which goal" in request["reply"]
    plan = prepare_turn("improve team engagement", chat)
    plan_reply = followups.answer_team_question(plan["question"], record,
                                                 generate=generate, kind=plan["kind"],
                                                 goal=plan["goal"])
    assert focus["item"] in plan_reply["answer"]
    assert plan_reply["evidence"]["manager_coach"]["suggested_actions"] == record["plan_basis"]["suggested_actions"]
    assert all("T001" not in prompt for prompt in prompts)


def test_unknown_natural_question_reaches_verified_team_answer_and_scope_stays_bounded():
    record = _record()
    chat = conversation_for({}, ("bound",))
    turn = prepare_turn("What seems to be happening here?", chat,
                        interpret=lambda *_: {"kind": "explain", "goal": None})
    assert "reply" not in turn
    calls = []
    def generate(prompt, evidence):
        calls.append(prompt)
        return {"answer": ("The observed focus comparison and outcome result explain "
                "this team's Priority status; modeled risk is a separate signal."),
                "evidence": evidence, "sections": [followups.TEAM_SECTION]}
    result = followups.answer_team_question(turn["question"], record,
                                            generate=generate, kind=turn["kind"])
    assert calls and result["answer"].startswith("The observed")
    outside = followups.answer_team_question(
        "Show me an individual employee's result", record,
        generate=lambda *_: (_ for _ in ()).throw(AssertionError("provider called")))
    assert outside["blocked"] and "individual-employee" in outside["answer"]


def test_reportable_q12_and_performance_question_use_current_team_evidence():
    record = _record()
    facts = record["evidence"][followups.TEAM_SECTION]
    assert isinstance(facts["team_q12_average"], float)
    def no_provider(*_):
        raise AssertionError("verified scorecard should answer without Azure")
    q12 = followups.answer_team_question("About its Q12 situation", record,
                                         generate=no_provider, kind="explain")
    assert f"{facts['team_q12_average']:.2f}" in q12["answer"]
    performance = followups.answer_team_question(
        "Tell me about the team's performance", record, generate=no_provider,
        kind="explain", goal="improving performance")
    assert "no reportable team performance finding" in performance["answer"]
    assert f"{facts['team_q12_average']:.2f}" in performance["answer"]
    assert "T001" not in performance["answer"]


def test_available_observed_performance_is_described_without_claiming_a_tested_effect():
    data = _priority_fixture(12, 2).assign(performance_rating=3.5)
    record = _record(data=data)
    response = followups.answer_team_question(
        "What performance evidence exists for this team?", record,
        kind="explain", generate=lambda *_: (_ for _ in ()).throw(
            AssertionError("provider called")))
    assert "observed performance rating" in response["answer"]
    assert "does not establish a cause" in response["answer"]
    assert "no reportable team performance finding" not in response["answer"]


def test_recorded_offer_summarizes_priority_and_risk_without_model():
    record = _record()
    response = followups.answer_team_question(
        "Summarize this team's flags", record, kind="offer",
        generate=lambda *_: (_ for _ in ()).throw(AssertionError("provider called")))
    assert "Priority:" in response["answer"]
    assert "Needs attention:" in response["answer"]
    assert "Separately" in response["answer"]
    assert response["blocked"]


def test_paraphrased_plan_and_deterministic_fallback_share_coach_basis():
    record = _record()
    focus = record["plan_basis"]["focus"]
    def generate(prompt, evidence):
        return {"answer": "A manager could discuss the team's expectations and ask "
                "which practice feels workable, then check team feedback later.",
                "evidence": evidence,
                "sections": [followups.TEAM_SECTION, "manager_coach"]}
    accepted = followups.answer_team_question("How can we help this team?", record,
                                               generate=generate, kind="plan",
                                               goal="improving team engagement",
                                               default_goal=True)
    assert focus["item"] in accepted["answer"]
    assert "project-written" in accepted["answer"]
    assert "starting engagement draft" in accepted["answer"]
    fallback = followups.safe_team_fallback(record, {"kind": "plan",
        "goal": "improving team engagement", "default_goal": True})
    assert focus["item"] in fallback["answer"]
    assert "No goal was specified" in fallback["answer"]
    assert record["plan_basis"]["suggested_actions"][0] in fallback["answer"]
    assert fallback["blocked"] and fallback["fallback"]


def test_rejected_generated_text_is_not_in_fallback_or_dialogue_state():
    record = _record()
    failed_text = "The confidential employee score is 999 and will prove success."
    def bad_generate(prompt, evidence):
        return {"answer": failed_text, "evidence": evidence,
                "sections": [followups.TEAM_SECTION, "manager_coach"]}
    prepared = {"question": "Make a plan", "kind": "plan",
                "goal": "improving team engagement"}
    chat = conversation_for({}, ("hr", "HR", "scope", "upload", "identity", "T000"))
    with pytest.raises(UnverifiedAnswerError) as caught:
        followups.answer_team_question(prepared["question"], record,
                                       generate=bad_generate, kind="plan",
                                       goal=prepared["goal"])
    from src.tools.agent_dialogue import remember_failure, recent_context
    remember_failure(chat, prepared, caught.value.issue_codes)
    safe = followups.safe_team_fallback(record, prepared)
    remember_turn(chat, prepared, safe["answer"], preserve_failure=True)
    assert failed_text not in safe["answer"]
    assert "999" not in recent_context(chat, prepared)
    assert "999" not in json.dumps(chat)
    assert chat["failed"]["question"] == "Make a plan"


def test_untracked_model_offer_is_rejected_before_display():
    record = _record()
    attempts = []
    def generate(prompt, evidence):
        attempts.append(prompt)
        return {"answer": "I can also generate a new plan. Would you like me to?",
                "evidence": evidence, "sections": [followups.TEAM_SECTION]}
    with pytest.raises(UnverifiedAnswerError):
        followups.answer_team_question("Explain the observed result", record,
                                       generate=generate, kind="explain")
    assert len(attempts) == 2


def test_user_sequence_recovers_and_uses_same_verified_team_after_navigation():
    from src.tools.agent_dialogue import (remember_failure, set_offer,
                                          recent_context)
    record = _record()
    state = {"user_id": "hr", "role": "HR", "upload_signature": "contents-A",
             "upload_identity": "session-A", "scope_signature": "hr-full"}
    key = conversation_binding(state, team_id="T000", priority_wave="wave 4")
    chat = conversation_for(state, key)

    performance = prepare_turn("Tell me about the team's performance", chat, team_mode=True)
    performance_reply = followups.answer_team_question(
        performance["question"], record, kind=performance["kind"],
        goal=performance["goal"], generate=lambda *_: (_ for _ in ()).throw(
            AssertionError("provider called")))
    assert "no reportable team performance finding" in performance_reply["answer"]
    remember_turn(chat, performance, performance_reply["answer"])

    q12 = prepare_turn("About its Q12 situation", chat, team_mode=True)
    q12_reply = followups.answer_team_question(q12["question"], record,
                                                kind=q12["kind"], goal=q12["goal"])
    assert "average Q12" in q12_reply["answer"]
    remember_turn(chat, q12, q12_reply["answer"])
    set_offer(chat, "summarize_team_flags")
    chat["messages"].append({"role": "assistant", "content": q12_reply["answer"]})
    assert conversation_for(state, key) is chat  # navigation away and back
    offered = prepare_turn("Sure, go ahead", chat, team_mode=True)
    summary = followups.answer_team_question(offered["question"], record,
                                             kind=offered["kind"])
    assert "Priority:" in summary["answer"] and "Needs attention:" in summary["answer"]
    remember_turn(chat, offered, summary["answer"])

    plan = prepare_turn("What should I do with this team?", chat, team_mode=True)
    assert plan["kind"] == "plan" and plan["goal"] == "improving team engagement"
    def reject(prompt, evidence):
        return {"answer": "A fabricated result is 999 and guarantees success.",
                "evidence": evidence, "sections": list(evidence)}
    with pytest.raises(UnverifiedAnswerError) as error:
        followups.answer_team_question(plan["question"], record, generate=reject,
                                       kind=plan["kind"], goal=plan["goal"])
    remember_failure(chat, plan, error.value.issue_codes)
    fallback = followups.safe_team_fallback(record, plan)
    remember_turn(chat, plan, fallback["answer"], preserve_failure=True)
    assert "999" not in json.dumps(chat)
    retry = prepare_turn("try again", chat, team_mode=True)
    assert retry["question"] == plan["question"] and retry["goal"] == plan["goal"]
    assert "999" not in recent_context(chat, retry)
    assert record["plan_basis"]["focus"]["item"] in fallback["answer"]
