"""Aggregate-only Manager presentation using the existing analytical tools."""

import re

import altair as alt
import pandas as pd
import streamlit as st

from src.auth import ALL_MY_TEAMS, MANAGER
from src.tools.data_ingestion import Q12_ITEMS
from src.tools.dashboard import kpi_tiles, latest_responses
from src.tools.insights import MIN_TEAM_SIZE, ITEM_LABELS, team_scorecard
from src.tools.longitudinal import INDEX, prepare, item_change, item_change_chart, survey_waves
from src.tools.manager_coach import coach_brief
from src.tools.manager_basis import manager_coaching_brief, manager_q12_scores
from src.tools.prediction import forecast_engagement, forecast_chart, explain_forecast
from src.tools.visualization import HIGH_COLOR, MUTED_COLOR, build_overview, score_gauge_chart
from src.tools.waves import latest_wave, wave_label
from src.ui import page_header, require_data


def reporting_allowed(df):
    """Apply the existing minimum to every selected team/survey reporting cell."""
    data = prepare(df)
    if data.empty or "team_id" not in data:
        return False
    keys = ["team_id"] + (["wave"] if "wave" in data else [])
    groups = data.groupby(keys)
    counts = groups["employee_id"].nunique() if "employee_id" in data else groups.size()
    expected = df[keys].drop_duplicates().dropna()
    return len(counts) == len(expected) and bool(counts.ge(MIN_TEAM_SIZE).all())


def scope_words(text):
    return re.sub(r"\bcompany\b", "selected scope", text, flags=re.IGNORECASE)


def _manager_trend_chart(trend, period_name):
    """Compact survey trend with each observed Q12 average shown above its point."""
    data = trend.assign(latest=trend["period"] == trend["period"].iloc[-1],
                        score_label=trend["mean"].map(lambda value: f"{value:.2f}"))
    lo, hi = float(data["mean"].min()), float(data["mean"].max())
    pad = max(0.1, (hi - lo) * 0.5)
    base = alt.Chart(data).encode(
        x=alt.X("period:O", title=None, sort=list(data["period"]),
                axis=alt.Axis(labelAngle=0, labelExpr=f"'{period_name.capitalize()} ' + datum.label",
                              domain=False, ticks=False, labelFontSize=10)),
        y=alt.Y("mean:Q", title=None, scale=alt.Scale(domain=[lo - pad, hi + pad]), axis=None),
        tooltip=[alt.Tooltip("period:O", title=period_name.capitalize()),
                 alt.Tooltip("mean:Q", title="Average score", format=".2f"),
                 alt.Tooltip("pct_engaged:Q", title="% engaged", format=".1f"),
                 alt.Tooltip("employees:Q", title="Employees", format=",")])
    area = base.mark_area(color=MUTED_COLOR, opacity=0.12, clip=True).encode(y2=alt.datum(lo - pad))
    line = base.mark_line(color=MUTED_COLOR, strokeWidth=2)
    dots = base.mark_circle(size=70).encode(
        color=alt.condition("datum.latest", alt.value(HIGH_COLOR), alt.value(MUTED_COLOR)))
    labels = base.mark_text(align="center", baseline="bottom", dy=-10,
                            color="#56615A", fontSize=11).encode(text="score_label:N")
    return (alt.layer(area, line, dots, labels).properties(height=110, width="container")
            .configure_view(stroke=None))


def _previous_wave_respondents(df):
    """Current survey respondents also seen, or not seen, in the preceding survey."""
    data = prepare(df)
    if "employee_id" not in data or "wave" not in data:
        return None
    waves = sorted(data["wave"].dropna().unique())
    if len(waves) < 2:
        return None
    previous = set(data.loc[data["wave"].eq(waves[-2]), "employee_id"].dropna())
    current = set(data.loc[data["wave"].eq(waves[-1]), "employee_id"].dropna())
    if not current:
        return None
    return len(current & previous), len(current - previous), wave_label(waves[-2])


def overview(df):
    scope = st.session_state["selected_manager_scope"]
    values = {tile["label"]: tile["value"] for tile in kpi_tiles(df)}
    intro = (f"For {scope.lower() if scope == ALL_MY_TEAMS else scope}, "
             f"{latest_responses(df):,} respondents in {wave_label(latest_wave(df))} "
             f"have an average Q12 score of {values.get('Average Q12 score', 'unavailable')}; "
             f"{values.get('Employees engaged', 'unavailable')} are classified as engaged.")
    overlap = _previous_wave_respondents(df)
    if overlap is not None:
        same, not_previous, previous_wave = overlap
        intro += (f" Compared with {previous_wave}, {same:,} respondents answered both surveys; "
                  f"{not_previous:,} current respondents did not answer that previous survey.")
    st.write(intro)
    st.html('<div style="height: 0.75rem" aria-hidden="true"></div>')
    card = build_overview(df)
    with st.container(border=True):
        columns = st.columns(3, gap="large")
        with columns[0]:
            st.html('<style>.st-key-manager_overview_gauge [data-testid="stVegaLiteChart"] {margin-top: -0.35rem;}</style>')
            with st.container(key="manager_overview_gauge"):
                st.caption("Average Q12 score (1-5)")
                st.altair_chart(score_gauge_chart(card["current"]), width="stretch")
        with columns[1]:
            st.caption("Engagement across surveys in your selected scope")
            st.html('<div style="height: 0.45rem" aria-hidden="true"></div>')
            st.altair_chart(_manager_trend_chart(card["trend"], card["period_name"]),
                            width="stretch")
        with columns[2]:
            st.caption("Engaged employees")
            st.html('<div style="height: 2rem" aria-hidden="true"></div>')
            st.metric("Engaged employees", values.get("Employees engaged", "Unavailable"),
                      label_visibility="collapsed")
    st.subheader("Focus", anchor=False)
    teams = team_scorecard(df, st.session_state.get("uploaded_analysis"))
    if len(teams) == 1:
        team = str(teams.iloc[0]["team_id"])
        focus = manager_coaching_brief(df, team, st.session_state.get("uploaded_analysis"))["focus"]
        st.write(f"Suggested discussion focus: {focus['label']} ({focus['item']}), "
                 f"the lowest reportable Q12 average ({focus['team']:.2f}) in the latest survey. "
                 "See Act for coaching details and Predictions for observed changes.")
    else:
        st.write("See Act for each team's lowest reportable Q12 discussion focus and "
                 "Predictions for observed changes.")


def _manager_q12_filter(items, action, item=None):
    prefix = "manager_q12"
    if action == "default" and st.session_state[f"{prefix}_default"]:
        chosen = []
    elif action == "all":
        chosen = list(items) if st.session_state[f"{prefix}_all"] else []
    else:
        chosen = [code for code in items if st.session_state[f"{prefix}_item_{code}"]]
    st.session_state[f"{prefix}_selection"] = chosen
    st.session_state[f"{prefix}_default"] = not chosen
    st.session_state[f"{prefix}_all"] = bool(chosen) and len(chosen) == len(items)
    for code in items:
        st.session_state[f"{prefix}_item_{code}"] = code in chosen


def _manager_q12_chart(df):
    scores = manager_q12_scores(df)
    st.subheader("Q12 scores by question", anchor=False)
    if scores.empty:
        st.info("No Q12 question has enough responses to display.")
        return
    items = scores["item"].tolist()
    prefix = "manager_q12"
    binding = (st.session_state.get("scope_signature"), tuple(items))
    if st.session_state.get(f"{prefix}_binding") != binding:
        st.session_state[f"{prefix}_binding"] = binding
        st.session_state[f"{prefix}_selection"] = []
        st.session_state[f"{prefix}_default"] = True
        st.session_state[f"{prefix}_all"] = False
        for code in items:
            st.session_state[f"{prefix}_item_{code}"] = False
    title_col, filter_col, sort_col, _ = st.columns(
        [5, 1, 1, 2], gap="small", vertical_alignment="center")
    title_col.caption("Average score (1-5) across your selected scope in the latest survey.")
    with filter_col.popover("Filter", width="content"):
        st.checkbox("Default", key=f"{prefix}_default",
                    on_change=_manager_q12_filter, args=(items, "default"))
        st.checkbox("Select all", key=f"{prefix}_all",
                    on_change=_manager_q12_filter, args=(items, "all"))
        for code in items:
            label = scores.loc[scores["item"].eq(code), "question"].iloc[0]
            st.checkbox(label, key=f"{prefix}_item_{code}",
                        on_change=_manager_q12_filter, args=(items, "item", code))
    with sort_col.popover("Sort", width="content"):
        sort = st.radio("Order", ["Poorest first", "Best first"],
                        key=f"{prefix}_sort", label_visibility="collapsed")
    poorest = sort == "Poorest first"
    ordered = scores.sort_values(["value", "item"], ascending=[poorest, True])
    chosen = st.session_state[f"{prefix}_selection"]
    shown = ordered.loc[ordered["item"].isin(chosen)] if chosen else ordered.head(3)
    shown = shown.copy()
    shown["leading"] = False
    shown.loc[shown.index[0], "leading"] = True
    shown["score_label"] = shown["value"].map(lambda value: f"{value:.2f}")
    st.caption(("Three lowest" if poorest else "Three highest") + " reportable questions"
               if not chosen else "Selected reportable questions")
    base = alt.Chart(shown).encode(
        y=alt.Y("question:N", sort=shown["question"].tolist(),
                axis=alt.Axis(title=None, labelLimit=260, grid=False, domain=False)),
        x=alt.X("value:Q", scale=alt.Scale(domain=[0, 5]),
                axis=alt.Axis(title="Average Q12 score", values=[0, 1, 2, 3, 4, 5],
                              grid=True, gridColor="#E6E2D8", gridWidth=0.6, domain=False)),
        tooltip=[alt.Tooltip("question:N", title="Question"),
                 alt.Tooltip("value:Q", title="Average Q12", format=".2f"),
                 alt.Tooltip("respondents:Q", title="Responses", format=",")])
    lead_color, other_color = (("#8C2A3A", "#B9B1A8") if poorest
                                else ("#2F6B3F", "#9DBFA5"))
    bars = base.mark_bar(size=25).encode(
        color=alt.condition("datum.leading", alt.value(lead_color), alt.value(other_color)))
    lead_text = base.transform_filter(alt.datum.leading).mark_text(
        align="right", dx=-6, color="white", fontWeight="bold").encode(text="score_label:N")
    other_text = base.transform_filter(~alt.datum.leading).mark_text(
        align="right", dx=-6, color="black").encode(text="score_label:N")
    chart_col, _ = st.columns(2)
    with chart_col:
        st.altair_chart((bars + lead_text + other_text).properties(
            height=max(160, len(shown) * 38)).configure_view(stroke=None),
            width="stretch", alt="Average Q12 question scores in the selected Manager scope")


def act(df):
    analysis = st.session_state.get("uploaded_analysis")
    teams = team_scorecard(df, analysis)
    if teams.empty:
        st.info("No team meets the existing reporting requirements.")
        return
    with st.container(border=True):
        st.subheader("Where to start", anchor=False)
        for team in sorted(teams.team_id.unique()):
            brief = manager_coaching_brief(df, team, analysis=analysis)
            focus = brief["focus"]
            with st.container():
                st.markdown(f"**{team} - {focus['label']} ({focus['item']})**")
                st.write(f"Latest-survey Q12 average: {focus['team']:.2f}. "
                         "This is the team's lowest reportable question; it is a discussion starting point.")
                if focus["linked_outcomes"]:
                    st.write("In the scoped analysis, this factor is associated with "
                             + " and ".join(focus["linked_outcomes"]) + ".")
                for action in brief["actions"]:
                    st.write(f"- {action}")
        st.caption("Suggested practices are discussion starting points, not proven remedies.")
    with st.container(border=True):
        st.subheader("What changed", anchor=False)
        st.write(manager_largest_decline(df))
    with st.container(border=True):
        selected = st.session_state["selected_manager_scope"]
        if selected == ALL_MY_TEAMS:
            selected = str(teams.iloc[0]["team_id"]) if len(teams) == 1 else None
        if selected is None:
            st.info("Select one of your teams in the sidebar to generate a coaching note.")
        else:
            brief = manager_coaching_brief(df, selected, analysis=analysis)
            key = (st.session_state.get("scope_signature"), selected)
            notes = st.session_state.setdefault("coach_notes", {})
            note = notes.get(key)
            if st.session_state.get("manager_coach_visibility_binding") != key:
                st.session_state["manager_coach_visibility_binding"] = key
                st.session_state["manager_coach_expanded"] = bool(note)
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                if st.button("Generate Manager Coaching Note", key="manager_coach_write"):
                    with st.spinner("Writing from the verified team brief..."):
                        notes[key] = coach_brief(brief)
                    note = notes[key]
                    st.session_state["manager_coach_expanded"] = True
                expanded = st.session_state["manager_coach_expanded"]
                if st.button("\u25B2" if expanded else "\u25BC",
                             key="manager_coach_toggle",
                             help="Collapse coaching note" if expanded else "Expand coaching note",
                             disabled=not bool(note)):
                    st.session_state["manager_coach_expanded"] = not expanded
            if note and st.session_state["manager_coach_expanded"]:
                if note["source"] == "ai":
                    st.markdown(scope_words(note["text"]))
                    st.caption("AI-written coaching note from verified team results; every number was checked.")
                else:
                    st.info("AI coaching note is temporarily unavailable. Please try again.")
    with st.container(border=True):
        _manager_q12_chart(df)


def manager_largest_decline(df):
    """Read the same latest-two-wave Everyone result as Manager Predictions."""
    waves = survey_waves(df)
    if len(waves) < 2:
        return "At least two survey waves are needed to describe Q12 changes. See Predictions for details."
    table = manager_change_table(df, waves[-2], waves[-1], same_employees=False)
    if table.empty:
        return ("The latest two waves do not have enough reportable Q12 answers for this comparison. "
                "See Predictions for details.")
    declines = table.loc[table["Change (points)"].lt(0)].sort_values(
        ["Change (points)", "Question"])
    if declines.empty:
        return (f"No reportable Q12 average declined from {wave_label(waves[-2])} "
                f"to {wave_label(waves[-1])}. See Predictions for the full comparison.")
    row = declines.iloc[0]
    certainty = ("This decline passed the statistical check."
                 if row["Status"] == "Passed: fell"
                 else "This observed decline is statistically uncertain.")
    return (f"Largest observed decline from {wave_label(waves[-2])} to "
            f"{wave_label(waves[-1])}: {row['Question']} fell "
            f"{abs(row['Change (points)']):.2f} points (Everyone who answered). "
            f"{certainty} See Predictions for the full Everyone and Same people comparisons.")


def manager_change_interpretation(everyone, same, before, after, available):
    """Explain only the fixed latest-two-wave charts."""
    lead = (f"These charts compare {wave_label(before)} with {wave_label(after)}. "
            "Each bar shows the observed change in the average Q12 answer on the 1-5 scale. "
            "Right of zero is a rise; left is a fall. A longer bar is a larger recorded change. "
            "Everyone who answered includes each wave's respondents, while Same people "
            "follows only employees who answered both waves.")
    meaning = ("Color describes a separate statistical check, not whether the recorded movement happened. "
               "Green and burgundy bars passed the check for a rise or fall. A gray bar is "
               "Statistically uncertain: the recorded average moved, but this test did not provide "
               "enough evidence to confidently distinguish a continuing change from response variation. "
               "The check accounts for testing several Q12 questions. Passing does not establish a cause; "
               "not passing does not mean nothing happened.")
    if not all(available.values()):
        return lead + "\n\n" + meaning + "\n\n" + (
            "At least one view has too few matched or reportable responses to interpret its results.")
    def counts(result):
        items = result["table"].loc[result["table"]["measure"].ne(INDEX)]
        return (int(items["direction"].eq("Rose").sum()),
                int(items["direction"].eq("Fell").sum()),
                int(items["direction"].eq("No clear change").sum()))
    e = counts(everyone)
    m = counts(same)
    observed = (f"In this comparison, Everyone who answered has {e[0]} Q12 questions that passed "
                f"for a rise, {e[1]} that passed for a fall, and {e[2]} statistically uncertain. "
                f"Same people has {m[0]} that passed for a rise, {m[1]} that passed for a fall, "
                f"and {m[2]} statistically uncertain.")
    def clear_items(result):
        return set(result["table"].loc[
            result["table"]["measure"].ne(INDEX)
            & result["table"]["direction"].isin(["Rose", "Fell"]), "measure"])
    if clear_items(everyone) != clear_items(same):
        observed += (" The two views do not flag exactly the same questions. "
                     "Their respondent groups differ; these charts alone cannot establish why.")
    return lead + "\n\n" + meaning + "\n\n" + observed


def manager_change_table(df, before, after, same_employees):
    """Aggregate Q12 detail for the table's own wave selection."""
    data = prepare(df)
    first = data.loc[data["wave"].eq(before)]
    second = data.loc[data["wave"].eq(after)]
    result = item_change(df, same_employees=same_employees, before=before, after=after)
    findings = result["table"].set_index("measure")
    rows = []
    for item in [code for code in Q12_ITEMS if code in data]:
        if same_employees:
            paired = pd.concat(
                [first.set_index("employee_id")[item], second.set_index("employee_id")[item]],
                axis=1, keys=["before", "after"]).dropna()
            count_before = count_after = len(paired)
        else:
            count_before = int(first[item].count())
            count_after = int(second[item].count())
        if min(count_before, count_after) < MIN_TEAM_SIZE or item not in findings.index:
            continue
        finding = findings.loc[item]
        row = {"Question": f"{item} - {ITEM_LABELS.get(item, item)}",
               "Before": float(finding["before"]), "After": float(finding["after"]),
               "Change (points)": float(finding["change"]),
               "Status": ("Statistically uncertain" if finding["direction"] == "No clear change"
                          else f"Passed: {finding['direction'].lower()}"),
               "Before responses": count_before, "After responses": count_after}
        if same_employees:
            difference = paired["after"] - paired["before"]
            row.update({"Rose": int(difference.gt(0).sum()),
                        "Fell": int(difference.lt(0).sum()),
                        "Unchanged": int(difference.eq(0).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def predictions(df):
    st.subheader("Engagement forecast", anchor=False)
    forecast = forecast_engagement(df)
    st.write(explain_forecast(forecast))
    if forecast["available"]:
        st.altair_chart(forecast_chart(forecast), width="stretch")
    st.subheader("Everyone vs the same people", anchor=False)
    waves = survey_waves(df)
    if len(waves) < 2:
        st.info("At least two survey waves are needed to compare changes.")
        return
    before, after = waves[-2:]
    changes, available = {}, {}
    for same, column in zip((False, True), st.columns(2)):
        with column:
            st.markdown("**Same people**" if same else "**Everyone who answered**")
            change = item_change(df, same_employees=same)
            changes[same] = change
            table = change["table"]
            available[same] = not table.empty and bool(table["n"].ge(MIN_TEAM_SIZE).all())
            if not available[same]:
                st.info("Too few responses for this comparison under the existing reporting minimum.")
            else:
                st.altair_chart(item_change_chart(change, uncertain_label="Statistically uncertain"),
                                width="stretch")
    st.subheader("Interpretation", anchor=False)
    st.write(manager_change_interpretation(
        changes[False], changes[True], before, after, available))
    st.caption("These are aggregate survey changes. Forecasts are estimates, not individual predictions or guarantees.")
    st.subheader("Explore other waves - table only", anchor=False)
    from_col, to_col, view_col = st.columns(3)
    table_before = from_col.selectbox(
        "From", waves[:-1], index=len(waves) - 2, format_func=wave_label,
        key="manager_change_table_before")
    later = [wave for wave in waves if wave > table_before]
    table_after = to_col.selectbox(
        "To", later, index=len(later) - 1, format_func=wave_label,
        key=f"manager_change_table_after_{table_before}")
    view = view_col.selectbox(
        "View", ["Everyone who answered", "Same people"],
        key="manager_change_table_view")
    detail = manager_change_table(
        df, table_before, table_after, same_employees=view == "Same people")
    if detail.empty:
        st.info("No Q12 question has enough reportable answers for this table comparison.")
    else:
        st.dataframe(detail, hide_index=True, width="stretch")
        st.caption("Counts describe only reportable answers in the selected waves. "
                   "The table controls do not change the charts or Interpretation above.")


def trust():
    summary = st.session_state.get("health_report", {}).get("summary", {})
    st.subheader("Data quality in your selected scope", anchor=False)
    for name, column in zip(("checks_run", "pass", "warn", "fail"), st.columns(4)):
        column.metric({"checks_run": "Checks run", "pass": "Passed", "warn": "Warnings", "fail": "Errors"}[name],
                      summary.get(name, "Unavailable"), border=True)
    st.markdown("""- **Checks run:** Automated data-quality checks applied to this upload and selected scope.
- **Passed:** Checks that met their criteria.
- **Warnings:** Findings to review; they do not automatically block analysis.
- **Errors:** Failed checks that may block the affected analysis or outcome.""")
    st.write("Survey summaries describe respondents in your selected teams. Outcome models use the newest survey with observed outcomes; forecasts require sufficient survey history and existing validation checks.")
    st.write(f"Detailed reporting requires at least {MIN_TEAM_SIZE} respondents. Individual responses, employee risk scores, and raw exports are not available in this view.")
    st.write("Associations do not establish cause and effect. Survey nonresponse, small samples, and changes in team membership can affect interpretation. Use the results to guide team conversations.")


def tools(df):
    from src.tools.action_tools import resources_for, links_markdown, DISCLAIMER
    from src.ask_ai_workspace import render_board_deck, render_chat
    from src.tools.agent_dialogue import conversation_binding, conversation_for
    from src.tools.analyst_catalog import AnalystContext, EvidenceUnavailable
    from src.tools.financial import Assumptions
    from src.tools.manager_deck import seed_manager_deck
    from src.tools.result_contract import CONTRACT_VERSION, RULE_VERSIONS

    teams = team_scorecard(df, st.session_state.get("uploaded_analysis"))
    available = tuple(sorted(teams["team_id"].astype(str).unique()))
    selected = st.session_state.get("selected_manager_scope")
    active_team = (
        selected if selected in available else
        available[0] if len(available) == 1 else None)

    if active_team is None:
        st.info(
            "Select one of your authorized teams in the sidebar to use Ask AI "
            "and build its Board deck.")
        resource_tab = st.tabs(["Resources"])[0]
        with resource_tab:
            items = list(dict.fromkeys(
                teams["focus_item"])) if not teams.empty else []
            for item in items or [None]:
                if item:
                    st.markdown(f"**{ITEM_LABELS.get(item, item)}**")
                st.markdown(links_markdown(resources_for(item)))
            st.caption(DISCLAIMER)
        return

    assumptions = (
        st.session_state.get("assumptions")
        or Assumptions(headcount=len(df)))
    user_id = st.session_state.get("user_id") or st.session_state.get("manager_id")
    upload_signature = (
        st.session_state.get("upload_signature")
        or f"manager-session:{user_id}:{len(df)}")
    scope_signature = (
        st.session_state.get("scope_signature")
        or f"{upload_signature}:{active_team}")
    ctx = AnalystContext(
        df=df,
        analysis=st.session_state.get("uploaded_analysis"),
        change=st.session_state.get("change_analysis"),
        assumptions=assumptions,
        user_id=user_id or "",
        role=MANAGER,
        upload_signature=upload_signature,
        scope_signature=scope_signature,
        manager_id=st.session_state.get("manager_id"),
        selected_team=active_team,
        health_report=st.session_state.get("health_report"),
    )
    binding = conversation_binding(
        st.session_state, team_id=active_team,
        priority_wave=latest_wave(df), reportability=latest_responses(df),
        assumptions_signature=repr(assumptions))
    binding = (*binding, (CONTRACT_VERSION, tuple(sorted(RULE_VERSIONS.items()))))
    dialogue = conversation_for(st.session_state, binding)
    try:
        seed_manager_deck(dialogue, ctx)
    except Exception:
        # The transactional seeder leaves no partial default deck. Keep the
        # authorized Tools page usable and allow a later rerun to retry.
        st.info("The default Board deck is temporarily unavailable. You can try again later.")

    chat_tab, deck_tab, resource_tab = st.tabs(
        ["Ask AI", "Board deck", "Resources"])
    with chat_tab:
        st.caption(
            f"Discussing Team {active_team}. Answers and artifacts use only "
            "this account's current authorized, reportable results.")
        render_chat(
            ctx, dialogue,
            welcome=(
                "Ask about this team's engagement, Q12 questions, observed "
                "changes, valid forecasts, or the same coaching basis used in Act. "
                "I separate observed evidence, modeled estimates, and suggested actions."),
            examples=[
                "What should I discuss with this team first?",
                "Create a line chart of average Q12 across surveys.",
                "What changed in the latest two surveys?",
                "Add the Q12 trend chart to the Board deck.",
            ],
            input_placeholder="Ask about this authorized team...",
            key_prefix="manager_ask_ai",
        )
    with deck_tab:
        render_board_deck(
            ctx, dialogue,
            file_name=f"team_{active_team}_engagement_deck.pdf")
    with resource_tab:
        st.subheader("Team action resources", anchor=False)
        items = list(dict.fromkeys(
            teams["focus_item"])) if not teams.empty else []
        for item in items or [None]:
            if item:
                st.markdown(f"**{ITEM_LABELS.get(item, item)}**")
            st.markdown(links_markdown(resources_for(item)))
        st.caption(DISCLAIMER)


def render(entry):
    if not st.session_state.get("authenticated") or st.session_state.get("role") != MANAGER:
        st.stop()
    page_header(entry["title"], entry["icon"], "")
    df, validation = require_data()
    if not validation["is_valid"] or not reporting_allowed(df):
        st.info(f"Detailed results are unavailable: each selected team and survey must meet the existing minimum of {MIN_TEAM_SIZE} respondents and data validation requirements.")
        return
    try:
        if entry["title"] == "Trust":
            trust()
        else:
            {"Overview": overview, "Act": act, "Predictions": predictions, "Tools": tools}[entry["title"]](df)
    except (ValueError, KeyError):
        st.info("This analysis is unavailable for the selected teams and survey history.")
