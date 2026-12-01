# PROCESS 1 – IMPORTS

import streamlit as st

from src.auth import HR
from src.agent import ask_agent
from src.tools.agent_context import (
    check_numbers,
    fact_sheet,
    focus_context,
    generate_verified_reply,
    public_answer_failure,
    UnverifiedAnswerError,
    route_sections,
)
from src.tools.analytics import analyze_dataframe
from src.tools.longitudinal import analyze_change, survey_waves
from src.tools.waves import latest_wave, model_sample
from src.tools.agent_dialogue import (
    DECK_MANIFEST_KEY,
    clear_thread,
    conversation_binding,
    conversation_for,
    interpret_with_model,
    prepare_turn,
    recent_context,
    remember_failure,
    remember_turn,
    set_offer,
    superseded_for,
)
from src.tools.team_followups import (
    HANDOFF_KEY,
    TEAM_QUERY_KEY,
    UPLOAD_QUERY_KEY,
    WAVE_QUERY_KEY,
    DEPARTMENT_QUERY_KEY,
    accept_team_link,
    answer_team_question,
    build_team_record,
    clear_team_handoff,
    current_team_handoff,
    generate_team_answer,
    safe_team_fallback,
)
from src.tools.analyst_catalog import AnalystContext, EvidenceUnavailable, execute, revalidate_result
from src.tools.result_contract import CONTRACT_VERSION, RULE_VERSIONS
from src.tools.view_handoff import (
    VIEW_QUERY_KEY, VIEW_STATE_KEY, accept_view_link, current_view_handoff,
)
from src.tools.analyst_runtime import run_turn
from src.tools.analyst_artifacts import ArtifactError, edit_deck, preview_and_pdf, refresh_manifest, render_chart, workspace
from src.tools.financial import Assumptions
from src.tools.insights import analysis_frame
from src.ui import page_header, require_data, run_statistical_analysis


# PROCESS 2 – HEADER

page_header(
    "Ask AI",
    ":material/chat:",
    "Ask about reportable results, create tables and charts, and build a custom Board deck.",
)

SECTION_NAMES = {
    "overview": "Overview",
    "trends": "Trends",
    "teams": "Teams",
    "predictions": "Predictions",
    "recommendations": "Recommendations",
    "financials": "Financials",
    "team_drilldown": "Team drill-down",
    "manager_coach": "Manager Coach basis",
}


EXAMPLES = [
    "Which teams should I worry about, and what will it cost?",
    "Is engagement getting better over time?",
    "What should managers do to improve productivity?",
    "Which departments are most likely to lose people next year?",
    "Give me a summary of everything.",
]

TEAM_EXAMPLES = [
    "Why is this team Priority?",
    "Why does this team need attention?",
    "Which observed comparison supports the flag?",
    "How should I read mixed or missing signals?",
    "What evidence should HR verify next?",
]

link_requested = TEAM_QUERY_KEY in st.query_params
view_link_requested = VIEW_QUERY_KEY in st.query_params
link_accepted = False
if link_requested:
    st.session_state.pop(VIEW_STATE_KEY, None)
    link_accepted = accept_team_link(
        st.session_state, st.query_params.get(TEAM_QUERY_KEY),
        st.query_params.get(UPLOAD_QUERY_KEY),
        requested_wave=st.query_params.get(WAVE_QUERY_KEY),
        filters={"department": st.query_params.get(DEPARTMENT_QUERY_KEY)})
if view_link_requested:
    clear_team_handoff(st.session_state)
    link_accepted = accept_view_link(
        st.session_state, st.query_params.get(VIEW_QUERY_KEY),
        st.query_params.get(UPLOAD_QUERY_KEY), st.query_params.get(WAVE_QUERY_KEY))
if link_requested or view_link_requested:
    for key in (TEAM_QUERY_KEY, VIEW_QUERY_KEY, UPLOAD_QUERY_KEY, WAVE_QUERY_KEY, DEPARTMENT_QUERY_KEY):
        if key in st.query_params:
            del st.query_params[key]


# PROCESS 3 – DATA AND EVIDENCE

df = st.session_state.get("uploaded_data")

if df is not None:

    # Stops the page when the data health check blocked every analysis.
    require_data()

    # The agent needs the analyses behind every page; run any that are missing once.
    has_outcomes = bool(st.session_state.get("uploaded_validation", {})
                        .get("capabilities", {}).get("outcomes"))
    missing = (has_outcomes and st.session_state.get("uploaded_analysis") is None) or (
        len(survey_waves(df)) >= 2 and st.session_state.get("change_analysis") is None)

    if missing:
        with st.spinner("Preparing the analyses the agent answers from..."):
            if has_outcomes and st.session_state.get("uploaded_analysis") is None:
                run_statistical_analysis()
            if len(survey_waves(df)) >= 2 and st.session_state.get("change_analysis") is None:
                try:
                    st.session_state["change_analysis"] = analyze_change(df)
                except ValueError:
                    pass

    analysis = st.session_state.get("uploaded_analysis")
    if analysis is None:
        st.caption("Answering from verified survey results. Business outcomes are not available yet.")
    else:
        st.caption(
            f":material/check_circle: Answering from **{st.session_state.get('uploaded_name')}** "
            f"· {analysis['sample_size']:,} employees in the statistical models."
        )

else:

    analysis = None
    st.caption(
        ":material/info: No data uploaded, so the agent answers from the development "
        "dataset (statistics, trends, team risk, recommendations and costs). Upload your "
        "own survey data to get answers about your organization."
    )


def context_for(question):
    """Verified facts for this question: the sections it needs from the fact sheet
    built at upload, narrowed to the surveys the question names."""
    if df is None:
        return None, []
    sections = route_sections(question)
    key = repr(st.session_state.get("assumptions"))
    stored = st.session_state.get("agent_fact_sheet")
    if not stored or stored.get("key") != key:     # new upload or new cost assumptions
        stored = {"key": key, "sheet": fact_sheet(
            df, analysis, st.session_state.get("change_analysis"),
            st.session_state.get("assumptions"))}
        st.session_state["agent_fact_sheet"] = stored
    return focus_context(stored["sheet"], question, sections), sections


# Rebuild the selected team's evidence from the current upload. The handoff
# itself carries no facts and is invalid for another role or upload.
had_handoff = HANDOFF_KEY in st.session_state
active_team = current_team_handoff(st.session_state)
active_view = current_view_handoff(st.session_state) if active_team is None else None
team_record = None
if active_team is not None and df is not None and st.session_state.get("role") == HR:
    try:
        team_record = build_team_record(
            df, analysis, active_team, st.session_state.get("health_report"))
    except (KeyError, ValueError, IndexError):
        team_record = {"status": "unavailable",
                       "message": "This team's evidence is unavailable in the current upload. Review Team drill-down."}
    if team_record["status"] == "unavailable":
        clear_team_handoff(st.session_state)
        active_team = None

team_facts = (team_record or {}).get("evidence", {}).get("team_drilldown", {})
current_assumptions = (st.session_state.get("assumptions") or
                       Assumptions(headcount=len(analysis_frame(df)))) if df is not None else None
stored_audit = st.session_state.get("audit_result") or {}
current_audit = (stored_audit.get("audit") if analysis is not None and
                 stored_audit.get("key") == (
                     st.session_state.get("upload_signature"), id(analysis),
                     repr(current_assumptions)) else None)
binding = conversation_binding(
    st.session_state, team_id=active_team,
    priority_wave=team_facts.get("priority_model_wave") if active_team else latest_wave(df) if df is not None else None,
    risk_wave=team_facts.get("risk_survey_wave") if active_team else None,
    reportability=team_facts.get("respondents_in_priority_model_wave") if active_team else None,
)
# Keep financial assumptions in the thread identity without requiring a newly
# loaded helper signature in an already-running Streamlit process.
binding = (*binding, repr(st.session_state.get("assumptions")),
           repr(st.session_state.get("active_strengths_identity")),
           id(current_audit) if current_audit is not None else None,
           (CONTRACT_VERSION, tuple(sorted(RULE_VERSIONS.items()))))
if st.session_state.get("_team_chat_binding") != binding:
    for key in ("pending_question", "example_pills"):
        st.session_state.pop(key, None)
    st.session_state["_team_chat_binding"] = binding
dialogue = conversation_for(st.session_state, binding)
current_ctx = (AnalystContext(
    df=df, analysis=analysis, change=st.session_state.get("change_analysis"),
    assumptions=current_assumptions,
    user_id=st.session_state.get("user_id", ""), role=st.session_state.get("role", ""),
    upload_signature=st.session_state.get("upload_signature", ""),
    scope_signature=st.session_state.get("scope_signature", ""),
    manager_id=st.session_state.get("manager_id"), selected_team=active_team,
    health_report=st.session_state.get("health_report"),
    traps=(st.session_state.get("trap_checks") or {}).get("with_findings"),
    strengths_data=st.session_state.get("active_strengths"),
    strengths_source=st.session_state.get("active_strengths_source"),
    strengths_signature=repr(st.session_state.get("active_strengths_identity")),
    audit_result=current_audit)
    if df is not None else None)
if active_view is not None and current_ctx is not None:
    try:
        active_result = execute(current_ctx, active_view["operation"], active_view["arguments"])
        if active_result["rule_id"] != active_view["rule_id"]:
            raise EvidenceUnavailable("That view is no longer available.")
    except (EvidenceUnavailable, KeyError, TypeError, ValueError):
        st.session_state.pop(VIEW_STATE_KEY, None)
        active_view = None
if active_team:
    dialogue["active_view"] = dict(st.session_state[HANDOFF_KEY])
elif active_view:
    dialogue["active_view"] = dict(active_view)
else:
    dialogue.pop("active_view", None)
if had_handoff and active_team is None and not view_link_requested:
    st.info("The selected-team context is no longer available. Choose a reportable team in Team drill-down.")
elif link_requested and not link_accepted:
    st.info("The selected-team link is no longer valid. Choose a reportable team in Team drill-down.")
if active_team:
    team_col, leave_col = st.columns([4, 1], vertical_alignment="center")
    team_col.info(f"Discussing Team {active_team} from the current upload's Team drill-down evidence.")
    if leave_col.button("Leave team context"):
        clear_team_handoff(st.session_state)
        for key in ("pending_question", "example_pills", "_team_chat_binding"):
            st.session_state.pop(key, None)
        st.rerun()
elif active_view:
    view_col, leave_col = st.columns([4, 1], vertical_alignment="center")
    view_col.info("Discussing the current Team drill-down heatmap and its stated ranking basis.")
    if leave_col.button("Leave view context"):
        st.session_state.pop(VIEW_STATE_KEY, None)
        dialogue.pop("active_view", None)
        st.rerun()


# PROCESS 4 – CHAT CONTROLS

WELCOME = (
    "Hello. Ask me anything about engagement in your organization: which teams need "
    "support, what is changing, what managers should do, or what it is worth. I only use "
    "verified results and never discuss individual employees."
)
TEAM_WELCOME = (
    "Ask about this team's Priority and Needs attention signals, the observed comparisons, "
    "missing evidence, or what HR should verify next. I can also draft a tentative plan "
    "for a goal you choose, using the same focus and project-curated practices as Manager Coach."
)
welcome = TEAM_WELCOME if active_team else WELCOME

AVATARS = {"assistant": ":material/smart_toy:", "user": ":material/person:"}

if not dialogue["messages"]:
    dialogue["messages"].append({"role": "assistant", "content": welcome})
st.session_state.messages = dialogue["messages"]


def ask_example():
    """Pill clicked: queue its question and clear the pill."""
    st.session_state["pending_question"] = st.session_state["example_pills"]
    st.session_state["example_pills"] = None


def clear_chat():
    clear_thread(dialogue)
    dialogue["messages"].append({"role": "assistant", "content": welcome})
    st.session_state.messages = dialogue["messages"]


# Examples wrap in a wide column; the clear button sits on the right.
examples_col, clear_col = st.columns([5, 1], vertical_alignment="top")

examples_col.pills(
    "Try a question",
    options=TEAM_EXAMPLES if active_team else EXAMPLES,
    key="example_pills",
    on_change=ask_example,
)

clear_col.button(
    "Clear",
    icon=":material/restart_alt:",
    on_click=clear_chat,
    disabled=len(st.session_state.messages) <= 1,
    width="stretch",
    help="Start a new conversation.",
)


# PROCESS 5 – CHAT HISTORY

def safe(text):
    """Escape '$' so amounts like $5.5M and $465K are not read as a math formula."""
    return text.replace("$", "\\$")


def readable(value):
    """One section of evidence as short markdown bullets."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        lines = []
        for v in value:
            lines += readable(v) if not isinstance(v, dict) else [
                "; ".join(f"{k.replace('_', ' ')}: {x}" for k, x in v.items()
                          if not isinstance(x, (list, dict)))]
        return lines
    if isinstance(value, dict):
        lines = []
        for k, v in value.items():
            if isinstance(v, (str, int, float)) or v is None:
                lines.append(f"{k.replace('_', ' ').capitalize()}: {v}")
            else:
                lines += readable(v)
        return lines
    return [str(value)]


def show_sources(message):

    if message.get("result_ids"):
        results = workspace(dialogue)["results"]
        available = [results[rid] for rid in message["result_ids"]
                     if rid in results and current_ctx is not None and
                     revalidate_result(current_ctx, results[rid])]
        if len(available) != len(message["result_ids"]):
            st.caption("Evidence for this answer is no longer current; retrieve it again before using it.")
            return
        if available:
            with st.expander("Based on: " + ", ".join(dict.fromkeys(r["source"] for r in available)),
                             icon=":material/fact_check:"):
                for result in available:
                    st.write(f"**{result['source']} · {result['measure']}** — {result['rule']}")
                    if result["caveat"]:
                        st.caption(result["caveat"])
        return

    if message.get("unverified"):
        st.caption(
            ":material/warning: Could not trace these figures to the verified results: "
            + ", ".join(f"{n:g}" for n in message["unverified"])
            + ". Check them on the relevant page before sharing."
        )

    if not message.get("sections"):
        return

    with st.expander(
        "Based on: " + ", ".join(SECTION_NAMES[s] for s in message["sections"]),
        icon=":material/fact_check:",
    ):
        evidence = message.get("evidence") or {}
        if "statistical_findings" in evidence:
            st.caption("Plus the detailed statistical findings for the question asked.")
        for name in message["sections"]:
            if name in evidence:
                st.markdown(f"**{SECTION_NAMES[name]}**")
                st.markdown("\n".join(f"- {line}" for line in readable(evidence[name])[:12])
                            .replace("$", "\\$"))


def show_artifacts(message):
    book = workspace(dialogue)
    for artifact_id in message.get("artifact_ids", []):
        artifact = book["artifacts"].get(artifact_id)
        if artifact is None or artifact["result_id"] not in book["results"]:
            continue
        result = book["results"][artifact["result_id"]]
        if current_ctx is None or not revalidate_result(current_ctx, result):
            st.caption("This artifact is stale or inaccessible; retrieve current evidence to replace it.")
            continue
        st.markdown(f"**{artifact['spec']['title']}**")
        if artifact["kind"] == "finding":
            st.write(result["values"] or result["rows"][:3])
        elif artifact["kind"] == "table":
            import pandas as pd
            st.dataframe(pd.DataFrame(result["rows"] or [result["values"]]),
                         hide_index=True, width="stretch")
        else:
            st.altair_chart(render_chart(dialogue, artifact), width="stretch")
        st.caption(f"{result['source']} · {result['rule']} · {result['wave'] or 'current survey'}")


for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "assistant" and message.get("result_ids"):
            saved = workspace(dialogue)["results"]
            if current_ctx is None or any(
                    rid not in saved or not revalidate_result(current_ctx, saved[rid])
                    for rid in message["result_ids"]):
                st.caption("Superseded answer. Retrieve the current result before using this response.")
                continue
        st.markdown(safe(message["content"]))
        if message.get("mode") == "ai":
            st.caption("AI-generated explanation from verified results")
        show_sources(message)
        show_artifacts(message)

if workspace(dialogue)["active_deck"]:
    with st.expander("Custom Board deck", icon=":material/slideshow:"):
        deck = workspace(dialogue)["decks"].get(workspace(dialogue)["active_deck"])
        if deck:
            st.write(f"**{deck['name']}** · {len(deck['slides'])} content slides")
            if deck.get("audience") or deck.get("purpose"):
                st.caption(" · ".join(x for x in (deck.get("audience"), deck.get("purpose")) if x))
            try:
                previews, pdf = preview_and_pdf(dialogue, ctx=current_ctx)
                for preview in previews:
                    st.image(preview, width="stretch")
                st.download_button("Download custom deck (PDF)", pdf,
                                   file_name="engagai_custom_deck.pdf", mime="application/pdf")
            except ArtifactError as exc:
                st.caption(str(exc))
            fresh_artifacts = [a for a in workspace(dialogue)["artifacts"].values()
                               if current_ctx is not None and
                               revalidate_result(current_ctx, workspace(dialogue)["results"][a["result_id"]])]
            if deck["slides"] and fresh_artifacts:
                st.caption("Select a current artifact to explicitly update a pinned slide.")
                slide_number = st.selectbox("Slide to update", range(1, len(deck["slides"]) + 1))
                chosen = st.selectbox("Current artifact", fresh_artifacts,
                                      format_func=lambda a: a["spec"]["title"])
                if st.button("Update slide"):
                    edit_deck(dialogue, action="update_slide", index=slide_number,
                              artifact_id=chosen["artifact_id"])
                    st.rerun()

previous_contexts = superseded_for(st.session_state, binding)
if previous_contexts:
    with st.expander("Superseded previous context"):
        st.caption("These earlier words describe a different wave, assumption, rule or reporting state. They are not current evidence.")
        for previous in previous_contexts:
            for old_message in previous["messages"]:
                st.markdown(f"**{old_message['role'].title()}:** {safe(old_message['content'])}")

manifests = st.session_state.get(DECK_MANIFEST_KEY, [])
matching_manifests = [m for m in manifests if current_ctx is not None and
                      m.get("owner") == current_ctx.user_id and
                      m.get("role") == current_ctx.role and
                      m.get("context") == current_ctx.selected_team]
if matching_manifests:
    st.warning("A custom deck from the previous upload is stale. Refresh its slides from current results before preview or export.")
    if st.button("Refresh previous deck"):
        try:
            refresh_manifest(dialogue, current_ctx, matching_manifests[0])
            st.session_state[DECK_MANIFEST_KEY].remove(matching_manifests[0])
            st.rerun()
        except ArtifactError as exc:
            st.caption(str(exc))
    if st.button("Remove previous deck"):
        st.session_state[DECK_MANIFEST_KEY].remove(matching_manifests[0])
        st.rerun()


# PROCESS 6 – ASK

typed = st.chat_input("Ask about this team's verified evidence..." if active_team
                      else "Ask a question about employee engagement...")
user_question = typed or st.session_state.pop("pending_question", None)

if user_question:

    st.session_state.messages.append({"role": "user", "content": user_question})

    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_question)

    if df is not None:
        with st.spinner("Checking the current, authorized results..."):
            reply = run_turn(current_ctx, dialogue, user_question)
        st.session_state.messages.append({
            "role": "assistant", "content": reply["answer"], "mode": reply["mode"],
            "result_ids": list(dict.fromkeys(r["result_id"] for r in reply["results"])),
            "artifact_ids": list(dict.fromkeys(reply["artifacts"])),
        })
        st.rerun()

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):

        with st.spinner("Combining the verified results..."):

            prepared = None
            try:
                prepared = prepare_turn(user_question, dialogue,
                                        interpret=interpret_with_model,
                                        team_mode=bool(active_team))
                if "reply" in prepared:
                    result = {"answer": prepared["reply"], "sections": [],
                              "evidence": {}, "blocked": True}
                    sections = []
                else:
                    reference = recent_context(dialogue, prepared)
                    def with_reference(prompt):
                        return (prompt + "\n\nCONVERSATION_REFERENCE_NOT_EVIDENCE:\n" + reference)

                if "reply" not in prepared and active_team:
                    result = answer_team_question(
                        prepared["question"], team_record,
                        generate=lambda prompt, evidence: generate_team_answer(
                            with_reference(prompt), evidence),
                        kind=prepared["kind"], goal=prepared.get("goal"),
                        reference_kind=prepared.get("reference_kind"),
                        default_goal=prepared.get("default_goal", False))
                    sections = result.get("sections", [])
                elif "reply" not in prepared:
                    context, sections = context_for(prepared["question"])
                    result = generate_verified_reply(
                        prepared["question"],
                        lambda prompt: ask_agent(with_reference(prompt), analysis_override=analysis,
                                                 context=context, return_debug=True),
                        sections, context,
                    )

                if "reply" not in prepared:
                    if (active_team and prepared["kind"] == "explain" and
                            prepared.get("goal") == "improving team engagement" and
                            team_record["status"] == "ready"):
                        result["answer"] += (" I can also summarize this team's Priority and "
                                             "Needs attention status. Would you like that?")
                        set_offer(dialogue, "summarize_team_flags")
                    remember_turn(dialogue, prepared, result["answer"])

                answer = result["answer"]
                evidence = result.get("evidence") or {}
                message = {
                    "role": "assistant",
                    "content": answer,
                    # Uploaded data: sections from the cached context. No upload:
                    # the agent builds the development dataset's facts itself.
                    "sections": sections or result.get("sections", []),
                    "evidence": evidence if isinstance(evidence, dict) else {},
                    "mode": "verified" if result.get("blocked") else "ai",
                }

            except Exception as exc:
                if prepared is not None and "question" in prepared:
                    remember_failure(dialogue, prepared,
                                     getattr(exc, "issue_codes", ("provider_unavailable",)))
                if active_team and team_record and team_record["status"] == "ready" and prepared:
                    result = safe_team_fallback(team_record, prepared)
                    answer = result["answer"]
                    remember_turn(dialogue, prepared, answer, preserve_failure=True)
                    message = {"role": "assistant", "content": answer,
                               "sections": result["sections"],
                               "evidence": result["evidence"], "mode": "verified"}
                else:
                    answer = ("I couldn't verify that response. Your current goal is saved; "
                              "say 'try again' or review the verified dashboard results."
                              if isinstance(exc, UnverifiedAnswerError) else
                              public_answer_failure(None))
                    message = {"role": "assistant", "content": answer}
                    st.error(answer)

        if "sections" in message:
            st.markdown(safe(answer))
            if message.get("mode") == "ai":
                st.caption("AI-generated explanation from verified results")
            show_sources(message)

    st.session_state.messages.append(message)
    st.rerun()
