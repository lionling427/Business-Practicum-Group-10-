"""Shared uploaded-data Ask AI chat, artifact, and deck presentation."""

import streamlit as st

from src.tools.agent_dialogue import clear_thread
from src.tools.analyst_artifacts import (
    ArtifactError,
    edit_deck,
    deck_pptx, deck_previews,
    render_chart,
    workspace,
)
from src.tools.analyst_catalog import revalidate_result
from src.tools.analyst_runtime import run_turn


AVATARS = {"assistant": ":material/smart_toy:", "user": ":material/person:"}


def _safe(text):
    return str(text).replace("$", "\\$")


def _queue_example(prefix):
    key = f"{prefix}_examples"
    st.session_state[f"{prefix}_pending"] = st.session_state.get(key)
    st.session_state[key] = None


def show_sources(message, dialogue, ctx):
    ids = message.get("result_ids") or []
    if not ids:
        return
    saved = workspace(dialogue)["results"]
    results = [saved[result_id] for result_id in ids if result_id in saved]
    if (len(results) != len(ids) or
            any(not revalidate_result(ctx, result) for result in results)):
        st.caption(
            "Evidence for this answer is no longer current; retrieve it again.")
        return
    with st.expander(
            "Based on: " + ", ".join(dict.fromkeys(
                result["source"] for result in results)),
            icon=":material/fact_check:"):
        for result in results:
            st.write(
                f"**{result['source']} · {result['measure']}** — "
                f"{result['rule']}")
            if result["caveat"]:
                st.caption(result["caveat"])


def show_artifacts(message, dialogue, ctx):
    book = workspace(dialogue)
    for artifact_id in message.get("artifact_ids", []):
        artifact = book["artifacts"].get(artifact_id)
        if artifact is None:
            continue
        version_id = (message.get("artifact_versions") or {}).get(artifact_id)
        pinned = artifact.get("versions", {}).get(version_id) if version_id else None
        if version_id and pinned is None:
            st.caption("This artifact version is no longer available; retrieve current evidence.")
            continue
        if pinned:
            artifact = {**artifact, **pinned}
        if artifact["result_id"] not in book["results"]:
            continue
        result = book["results"][artifact["result_id"]]
        if not revalidate_result(ctx, result):
            st.caption(
                "This artifact is stale or inaccessible; retrieve current "
                "evidence to replace it.")
            continue
        st.markdown(f"**{artifact['spec']['title']}**")
        if artifact["kind"] == "finding":
            value = (result.get("values") or {}).get("value")
            st.write(f"{result['measure']}: {value:g} {result['unit']}" if
                     isinstance(value, (int, float)) else
                     f"{result['measure']} from {result['source']} is available for review.")
        elif artifact["kind"] == "plan":
            spec = artifact["spec"]
            evidence = spec["evidence"]
            st.caption(spec["label"])
            st.write(f"Goal: {spec['goal']}")
            st.write(f"Focus: {spec['focus']['label']} ({spec['focus']['item']})")
            st.caption(f"Team {evidence['team'] or result['arguments'].get('team_id')} · "
                       f"wave {evidence['wave']} · {evidence['respondents']} reportable responses · "
                       f"{evidence['focus_basis']}")
            for practice in spec["practices"]:
                st.write(f"• {practice}")
            st.caption(f"{spec['provenance']}. {spec['limitations']}")
        elif artifact["kind"] == "table":
            import pandas as pd
            st.dataframe(
                pd.DataFrame(result["rows"] or [result["values"]]),
                hide_index=True, width="stretch")
        else:
            st.altair_chart(
                render_chart(dialogue, artifact), width="stretch")
        st.caption(
            f"{result['source']} · {result['rule']} · "
            f"{result['wave'] or 'current survey'}")


def render_chat(ctx, dialogue, *, welcome, examples, input_placeholder,
                key_prefix="ask_ai"):
    """Render one identity-bound chat and execute uploaded-data turns."""
    if not dialogue["messages"]:
        dialogue["messages"].append({
            "role": "assistant", "content": welcome})

    controls, clear = st.columns([5, 1], vertical_alignment="top")
    controls.pills(
        "Try a question", options=examples,
        key=f"{key_prefix}_examples",
        on_change=_queue_example, args=(key_prefix,))
    if clear.button(
            "Clear", icon=":material/restart_alt:",
            disabled=len(dialogue["messages"]) <= 1,
            key=f"{key_prefix}_clear", width="stretch"):
        clear_thread(dialogue)
        dialogue["messages"].append({
            "role": "assistant", "content": welcome})
        st.rerun()

    for message in dialogue["messages"]:
        with st.chat_message(
                message["role"], avatar=AVATARS[message["role"]]):
            if message["role"] == "assistant" and message.get("result_ids"):
                saved = workspace(dialogue)["results"]
                if any(
                        result_id not in saved or
                        not revalidate_result(ctx, saved[result_id])
                        for result_id in message["result_ids"]):
                    st.caption(
                        "Superseded answer. Retrieve the current result before "
                        "using this response.")
                    continue
            st.markdown(_safe(message["content"]))
            if message.get("mode") == "ai":
                st.caption("AI-generated explanation from verified results")
            show_sources(message, dialogue, ctx)
            show_artifacts(message, dialogue, ctx)

    typed = st.chat_input(input_placeholder, key=f"{key_prefix}_input")
    question = typed or st.session_state.pop(
        f"{key_prefix}_pending", None)
    if not question:
        return
    dialogue["messages"].append({"role": "user", "content": question})
    with st.spinner("Checking the current, authorized results..."):
        reply = run_turn(ctx, dialogue, question)
    dialogue["messages"].append({
        "role": "assistant",
        "content": reply["answer"],
        "mode": reply["mode"],
        "result_ids": list(dict.fromkeys(
            result["result_id"] for result in reply["results"])),
        "artifact_ids": list(dict.fromkeys(reply["artifacts"])),
        "artifact_versions": {ident: workspace(dialogue)["artifacts"][ident]["version_id"]
                              for ident in reply["artifacts"]},
    })
    st.rerun()


def render_board_deck(ctx, dialogue, *, file_name="engagai_board_deck.pptx"):
    """Preview and export only the active deck's current authorized slides."""
    book = workspace(dialogue)
    deck = book["decks"].get(book["active_deck"])
    if not deck:
        st.info("Ask AI to create a deck or add a current chart first.")
        return
    st.write(f"**{deck['name']}** · {len(deck['slides'])} content slides")
    for slide in deck["slides"]:
        artifact = book["artifacts"].get(slide["artifact_id"])
        if artifact and artifact["kind"] == "plan":
            st.caption(f"{slide['title']} — Draft — requires user confirmation")
    if deck.get("audience") or deck.get("purpose"):
        st.caption(" · ".join(
            value for value in (deck.get("audience"), deck.get("purpose"))
            if value))
    omitted = deck.get("optional_omissions") or []
    if omitted:
        st.caption("Optional slides omitted because their evidence is not reportable "
                   "or enough survey waves are not available: " +
                   ", ".join(item["slide"] for item in omitted) + ".")
    try:
        previews = deck_previews(dialogue, ctx=ctx)
        for row in range(0, len(previews), 3):
            for image, column in zip(
                    previews[row:row + 3], st.columns(3)):
                column.image(image, width="stretch")
        st.download_button(
            "Download board deck (PowerPoint)", lambda: deck_pptx(dialogue, ctx=ctx),
            file_name=file_name,
            mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            icon=":material/slideshow:",
            type="primary")
    except ArtifactError:
        st.warning("A deck slide is unavailable or no longer current. Update or remove it before export.")
        return
    except Exception:
        st.warning("The Board deck preview is temporarily unavailable. Please try again later.")
        return

    fresh = [
        artifact for artifact in book["artifacts"].values()
        if artifact["result_id"] in book["results"] and
        revalidate_result(ctx, book["results"][artifact["result_id"]])
    ]
    if deck["slides"] and fresh:
        st.caption(
            "A pinned slide changes only when you explicitly update it.")
        slide_number = st.selectbox(
            "Slide to update", range(1, len(deck["slides"]) + 1),
            key="deck_slide_to_update")
        chosen = st.selectbox(
            "Current artifact", fresh,
            format_func=lambda artifact: artifact["spec"]["title"],
            key="deck_update_artifact")
        if st.button("Update slide", key="deck_update_slide"):
            edit_deck(
                dialogue, action="update_slide", index=slide_number,
                artifact_id=chosen["artifact_id"])
            st.rerun()
