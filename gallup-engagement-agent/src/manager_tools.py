"""Manager Tools: team-scoped Ask AI, custom Board deck and team resources."""

import pandas as pd
import streamlit as st

from src.tools.action_tools import DISCLAIMER, links_markdown, resources_for
from src.tools.agent_dialogue import DECK_MANIFEST_KEY, clear_thread, conversation_for
from src.tools.analyst_artifacts import (
    CHARTS, ArtifactError, create_artifact, edit_deck, export_pptx, finding_lines,
    preview_and_pdf, refresh_manifest, render_chart, revise_artifact, workspace,
)
from src.tools.analyst_catalog import EvidenceUnavailable, revalidate_result
from src.tools.manager_workbench import (
    EXAMPLES, PRESETS, USABLE, add_preset, exportable, focus_item, item_label,
    manager_binding, manager_context, manager_team_options, manager_turn,
    resolve_manager_team, slide_status,
)


STATUS_TEXT = {
    "current": ":green[Current]",
    "update_available": ":orange[Pinned to an earlier chart version]",
    "stale": ":red[Stale or no longer authorized]",
    "missing": ":red[Source no longer available]",
}


def _choose_team():
    options = manager_team_options(st.session_state)
    if not options:
        st.info("No authorized, reportable team is available for this account in the current upload.")
        return None
    team = resolve_manager_team(st.session_state)
    if team is None:
        # Several authorized teams: selection is limited to exactly those teams.
        choice = st.selectbox("Team", options, key="manager_tools_team")
        team = resolve_manager_team(st.session_state, choice)
    st.caption(f"Team {team} · only reportable results for this team in the current upload. "
               "Company, other-team and individual results are not available here.")
    return team


def _current(ctx, thread, result_ids):
    saved = workspace(thread)["results"]
    return [saved[rid] for rid in result_ids if rid in saved and revalidate_result(ctx, saved[rid])]


def _show_sources(results):
    with st.expander("Based on: " + ", ".join(dict.fromkeys(r["source"] for r in results)),
                     icon=":material/fact_check:"):
        for result in results:
            st.write(f"**{result['source']} · {result['measure']}** — {result['rule']}")
            st.caption(f"Wave: {result['wave'] or 'current survey'} · {result['evidence_type']}"
                       + (f" · {result['caveat']}" if result["caveat"] else ""))


def _show_artifact(ctx, thread, artifact):
    result = workspace(thread)["results"].get(artifact["result_id"])
    if result is None or not revalidate_result(ctx, result):
        st.caption("This chart is stale or no longer authorized; create it again from current results.")
        return
    if artifact["kind"] == "chart":
        st.altair_chart(render_chart(thread, artifact), width="stretch")
    elif artifact["kind"] == "table":
        st.dataframe(pd.DataFrame(result["rows"] or [result["values"]]), hide_index=True, width="stretch")
    else:
        st.markdown("\n".join(f"- {line}" for line in finding_lines(result)).replace("$", "\\$"))
    st.caption(f"{result['source']} · {result['rule']} · {result['wave'] or 'current survey'}")


# PROCESS 1 – ASK AI

def _queue_example():
    st.session_state["manager_pending_question"] = st.session_state["manager_example_pills"]
    st.session_state["manager_example_pills"] = None


def _ask(ctx, thread):
    messages = thread["messages"]
    top = st.columns([5, 1], vertical_alignment="top")
    top[0].pills("Try a question", EXAMPLES, key="manager_example_pills", on_change=_queue_example)
    if top[1].button("Clear", icon=":material/restart_alt:", disabled=not messages,
                     key="manager_clear_chat", width="stretch"):
        clear_thread(thread)
        st.rerun()

    for message in messages:
        with st.chat_message(message["role"]):
            ids = message.get("result_ids") or []
            if message["role"] == "assistant" and ids:
                current = _current(ctx, thread, ids)
                if len(current) != len(ids):
                    # Revalidate before showing stored content.
                    st.caption("Superseded answer: its evidence is no longer current for this team, "
                               "upload, scope or wave. Ask again for the current result.")
                    continue
            st.markdown(message["content"].replace("$", "\\$"))
            if message["role"] == "assistant":
                st.caption("AI-generated explanation from verified team results"
                           if message.get("mode") == "ai" else "Verified answer from app results")
                if ids:
                    _show_sources(current)
                for artifact_id in message.get("artifact_ids", []):
                    artifact = workspace(thread)["artifacts"].get(artifact_id)
                    if artifact:
                        _show_artifact(ctx, thread, artifact)

    typed = st.chat_input("Ask about your team's engagement...", key="manager_chat_input")
    question = typed or st.session_state.pop("manager_pending_question", None)
    if question:
        messages.append({"role": "user", "content": str(question)[:750]})
        with st.spinner("Checking your team's current, authorized results..."):
            reply = manager_turn(ctx, thread, question)
        messages.append({"role": "assistant", "content": reply["answer"], "mode": reply["mode"],
                         "result_ids": list(dict.fromkeys(r["result_id"] for r in reply["results"])),
                         "artifact_ids": list(dict.fromkeys(reply["artifacts"]))})
        st.rerun()


# PROCESS 2 – BOARD DECK

def _library(ctx, thread):
    book = workspace(thread)
    st.markdown("**1. Add verified team results**")
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    key = left.selectbox("Team chart or finding", list(PRESETS),
                         format_func=lambda k: PRESETS[k]["label"], key="manager_preset")
    if right.button("Add to chart library", icon=":material/add_chart:", key="manager_add_preset"):
        try:
            add_preset(thread, ctx, key)
            st.rerun()
        except (EvidenceUnavailable, ArtifactError) as exc:
            st.info(f"Unavailable: {exc}")

    used = {a["result_id"] for a in book["artifacts"].values()}
    from_chat = [r for rid, r in book["results"].items()
                 if rid not in used and r["availability"] in USABLE and (r["rows"] or r["values"])
                 and revalidate_result(ctx, r)]
    if from_chat:
        with st.expander("Use a result from your Ask AI conversation"):
            result = st.selectbox("Result", from_chat, key="manager_chat_result",
                                  format_func=lambda r: f"{r['source']} · {r['measure']} · {r['wave']}")
            kinds = ["finding"] + (["table", "chart"] if result["rows"] else [])
            kind = st.radio("Show as", kinds, horizontal=True, key="manager_chat_kind")
            spec = {}
            if kind == "chart":
                frame = pd.DataFrame(result["rows"])
                numeric = [c for c in frame if pd.api.types.is_numeric_dtype(frame[c])]
                c1, c2, c3 = st.columns(3)
                spec = {"x": c1.selectbox("X axis", list(frame), key="manager_chat_x"),
                        "y": c2.selectbox("Value", numeric, key="manager_chat_y"),
                        "chart_type": c3.selectbox("Chart", sorted(CHARTS), key="manager_chat_type")}
            if st.button("Add to chart library", key="manager_add_chat"):
                try:
                    create_artifact(thread, kind=kind, result_id=result["result_id"],
                                    title=str(result["measure"]).capitalize(), **spec)
                    st.rerun()
                except ArtifactError as exc:
                    st.info(str(exc))

    st.markdown("**2. Chart library**")
    if not book["artifacts"]:
        st.caption("Nothing yet. Add a verified team result above.")
        return
    for artifact in list(book["artifacts"].values()):
        aid = artifact["artifact_id"]
        version = artifact["versions"][artifact["version_id"]]["version"]
        with st.container(border=True):
            st.markdown(f"**{artifact['spec']['title']}** · {artifact['kind']} · version {version}")
            _show_artifact(ctx, thread, artifact)
            with st.popover("Edit", icon=":material/edit:"):
                title = st.text_input("Title", artifact["spec"]["title"], key=f"mt_title_{aid}")
                chart_type = (st.selectbox("Chart type", sorted(CHARTS),
                                           index=sorted(CHARTS).index(artifact["spec"]["chart_type"]),
                                           key=f"mt_type_{aid}")
                              if artifact["kind"] == "chart" else None)
                st.caption("Saving makes a new version. Slides keep their pinned version until "
                           "you choose to update them.")
                if st.button("Save new version", key=f"mt_save_{aid}"):
                    try:
                        revise_artifact(thread, aid, title=title, chart_type=chart_type)
                        st.rerun()
                    except ArtifactError as exc:
                        st.info(str(exc))
            deck = book["decks"].get(book["active_deck"])
            if st.button("Add to deck", key=f"mt_add_{aid}", disabled=deck is None,
                         help=None if deck else "Create a deck below first."):
                try:
                    edit_deck(thread, action="add", artifact_id=aid)
                    st.rerun()
                except ArtifactError as exc:
                    st.info(str(exc))


def _deck(ctx, thread):
    book = workspace(thread)
    st.markdown("**3. Custom Board deck**")
    deck = book["decks"].get(book["active_deck"])
    if deck is None:
        with st.form("manager_new_deck"):
            name = st.text_input("Deck name", f"Team {ctx.selected_team} engagement update")
            audience = st.text_input("Audience", "Leadership review")
            purpose = st.text_input("Purpose", "Team engagement results and next steps")
            if st.form_submit_button("Create deck"):
                edit_deck(thread, action="new", name=name, audience=audience, purpose=purpose)
                st.rerun()
        return

    with st.expander("Deck details"):
        name = st.text_input("Deck name", deck["name"], key="mt_deck_name")
        audience = st.text_input("Audience", deck["audience"], key="mt_deck_audience")
        purpose = st.text_input("Purpose", deck["purpose"], key="mt_deck_purpose")
        if st.button("Save details", key="mt_deck_save"):
            edit_deck(thread, action="rename", name=name, audience=audience, purpose=purpose)
            st.rerun()

    statuses = slide_status(thread, ctx)
    if not statuses:
        st.caption("Add charts or findings from the chart library.")
    for row in statuses:
        n = row["number"]
        with st.container(border=True):
            st.markdown(f"**Content slide {n}: {row['title']}** · version {row['version']} · "
                        f"{STATUS_TEXT[row['status']]}")
            cols = st.columns([3, 1, 1, 1, 1], vertical_alignment="bottom")
            title = cols[0].text_input("Slide title", row["title"], key=f"mt_slide_title_{n}",
                                       label_visibility="collapsed")
            actions = [
                (cols[1], "Rename", lambda: edit_deck(thread, action="slide_title", index=n, title=title)),
                (cols[2], "Up", lambda: edit_deck(thread, action="move", index=[n, n - 1]) if n > 1 else None),
                (cols[3], "Down", lambda: edit_deck(thread, action="move", index=[n, n + 1])
                 if n < len(statuses) else None),
                (cols[4], "Remove", lambda: edit_deck(thread, action="remove", index=n)),
            ]
            for column, label, action in actions:
                if column.button(label, key=f"mt_slide_{label}_{n}"):
                    action()
                    st.rerun()
            if row["status"] == "update_available":
                if st.button(f"Use latest chart version ({row['latest_version']})",
                             key=f"mt_slide_update_{n}"):
                    edit_deck(thread, action="update_slide", index=n)
                    st.rerun()

    if not statuses:
        return
    if not exportable(statuses):
        st.error("Preview and export are blocked: at least one slide is stale or no longer "
                 "authorized after a change in upload, scope, wave, rule version or assumptions. "
                 "Remove it, or add a fresh result and use that instead.")
        return
    if st.button("Build preview and exports", icon=":material/slideshow:", key="mt_build"):
        try:
            previews, pdf = preview_and_pdf(thread, f"Team {ctx.selected_team}", ctx=ctx)
            pptx = export_pptx(thread, f"Team {ctx.selected_team}", ctx=ctx)
        except ArtifactError as exc:
            st.error(str(exc))
            return
        for preview in previews:
            st.image(preview, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("Download deck (PDF)", pdf, file_name="team_deck.pdf",
                           mime="application/pdf", on_click="ignore", key="mt_pdf")
        c2.download_button("Download deck (PowerPoint)", pptx, file_name="team_deck.pptx",
                           mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                           on_click="ignore", key="mt_pptx")
        st.caption("Exports contain only aggregate, reportable results for this team; no employee records.")


def _previous_decks(ctx, thread):
    manifests = [m for m in st.session_state.get(DECK_MANIFEST_KEY, [])
                 if m.get("owner") == ctx.user_id and m.get("role") == ctx.role
                 and m.get("context") == ctx.selected_team]
    if not manifests:
        return
    st.warning("A deck from the previous upload is stale. Refresh its slides from current "
               "results before preview or export, or remove it.")
    c1, c2 = st.columns(2)
    if c1.button("Refresh previous deck", key="mt_refresh_manifest"):
        try:
            refresh_manifest(thread, ctx, manifests[0])
            st.session_state[DECK_MANIFEST_KEY].remove(manifests[0])
            st.rerun()
        except ArtifactError as exc:
            st.info(str(exc))
    if c2.button("Remove previous deck", key="mt_remove_manifest"):
        st.session_state[DECK_MANIFEST_KEY].remove(manifests[0])
        st.rerun()


# PROCESS 3 – PAGE

def render(df):
    team = _choose_team()
    if team is None:
        return
    try:
        ctx = manager_context(st.session_state, team)
    except EvidenceUnavailable as exc:
        st.info(str(exc))
        return
    thread = conversation_for(st.session_state, manager_binding(st.session_state, team))
    ask_tab, deck_tab, resources_tab = st.tabs(["Ask AI", "Board deck", "Resources"])
    with ask_tab:
        _ask(ctx, thread)
    with deck_tab:
        _previous_decks(ctx, thread)
        _library(ctx, thread)
        _deck(ctx, thread)
    with resources_tab:
        item = focus_item(ctx)
        st.subheader("Team action resources", anchor=False)
        if item:
            st.markdown(f"**Act focus: {item_label(item)} ({item})**")
        st.markdown(links_markdown(resources_for(item)))
        st.caption(DISCLAIMER)
