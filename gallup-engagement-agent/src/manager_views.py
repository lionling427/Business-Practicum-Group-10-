"""Aggregate-only Manager presentation using the existing analytical tools."""

import re

import streamlit as st

from src.auth import ALL_MY_TEAMS, MANAGER
from src.tools.dashboard import kpi_tiles, latest_responses
from src.tools.insights import MIN_TEAM_SIZE, ITEM_LABELS, manager_brief, brief_markdown, team_scorecard
from src.tools.longitudinal import prepare, item_change, item_change_chart, survey_waves
from src.tools.manager_coach import coach_brief
from src.tools.prediction import forecast_engagement, forecast_chart, explain_forecast
from src.tools.visualization import (build_overview, score_gauge_chart, trend_sparkline_chart,
                                     item_results, item_results_chart)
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


def overview(df):
    scope = st.session_state["selected_manager_scope"]
    values = {tile["label"]: tile["value"] for tile in kpi_tiles(df)}
    st.write(f"For {scope.lower() if scope == ALL_MY_TEAMS else scope}, "
             f"{latest_responses(df):,} respondents in {wave_label(latest_wave(df))} "
             f"have an average Q12 score of {values.get('Average Q12 score', 'unavailable')}; "
             f"{values.get('Employees engaged', 'unavailable')} are classified as engaged.")
    card = build_overview(df)
    columns = st.columns(3, gap="large")
    with columns[0]:
        st.altair_chart(score_gauge_chart(card["current"]), width="stretch")
        st.caption("Average Q12 score (1–5)")
    with columns[1]:
        st.altair_chart(trend_sparkline_chart(card["trend"], card["period_name"]), width="stretch")
        st.caption("Engagement across surveys in your selected scope")
    with columns[2]:
        st.altair_chart(item_results_chart(item_results(df)), width="stretch")
        st.caption("Agreement by Q12 question")


def act(df):
    analysis = st.session_state.get("uploaded_analysis")
    teams = team_scorecard(df, analysis)
    if teams.empty:
        st.info("No team meets the existing reporting requirements.")
        return
    st.subheader("Where to start", anchor=False)
    for team in sorted(teams.team_id.unique()):
        brief = manager_brief(df, team, analysis=analysis)
        focus = brief["focus"]
        with st.container(border=True):
            st.markdown(f"**{team} · {focus['label']} ({focus['item']})**")
            st.write(f"Focus score: {focus['team']:.2f}; selected-scope baseline: {focus['company']:.2f}.")
            if focus["linked_outcomes"]:
                st.write("In the scoped analysis, this factor is associated with "
                         + " and ".join(focus["linked_outcomes"]) + ".")
            for action in brief["actions"]:
                st.write(f"• {action}")
    st.caption("Modeled associations, not proven cause and effect. Suggested actions are common management practices.")
    st.subheader("Manager Coach", anchor=False)
    selected = st.session_state["selected_manager_scope"]
    if selected == ALL_MY_TEAMS:
        st.info("Select one of your teams in the sidebar to view the Manager Coach.")
        return
    brief = manager_brief(df, selected, analysis=analysis)
    key = (st.session_state.get("scope_signature"), selected)
    notes = st.session_state.setdefault("coach_notes", {})
    if st.button("Write coaching note", key="manager_coach_write"):
        with st.spinner("Writing from the verified team brief..."):
            notes[key] = coach_brief(brief)
    note = notes.get(key)
    if note and note["source"] == "ai":
        ai, verified = st.tabs(["AI coaching note", "Verified brief"])
        with ai:
            st.markdown(scope_words(note["text"]))
            st.caption("Written by AI from the verified brief; every number was checked against it.")
        with verified:
            st.markdown(scope_words(brief_markdown(brief)))
    else:
        st.markdown(scope_words(brief_markdown(brief)))
        if note:
            st.caption("Showing the verified brief instead. AI coaching is unavailable or could not be verified.")


def predictions(df):
    st.subheader("Engagement forecast", anchor=False)
    forecast = forecast_engagement(df)
    st.write(explain_forecast(forecast))
    if forecast["available"]:
        st.altair_chart(forecast_chart(forecast), width="stretch")
    st.subheader("Everyone vs the same people", anchor=False)
    if len(survey_waves(df)) < 2:
        st.info("At least two survey waves are needed to compare changes.")
        return
    for same, column in zip((False, True), st.columns(2)):
        with column:
            st.markdown("**Same people**" if same else "**Everyone who answered**")
            change = item_change(df, same_employees=same)
            table = change["table"]
            if table.empty or not table["n"].ge(MIN_TEAM_SIZE).all():
                st.info("Too few responses for this comparison under the existing reporting minimum.")
            else:
                st.altair_chart(item_change_chart(change), width="stretch")
    st.caption("These are aggregate survey changes. Forecasts are estimates, not individual predictions or guarantees.")


def trust():
    summary = st.session_state.get("health_report", {}).get("summary", {})
    st.subheader("Data quality in your selected scope", anchor=False)
    for name, column in zip(("checks_run", "pass", "warn", "fail"), st.columns(4)):
        column.metric({"checks_run": "Checks run", "pass": "Passed", "warn": "Warnings", "fail": "Errors"}[name],
                      summary.get(name, "Unavailable"), border=True)
    st.write("Survey summaries describe respondents in your selected teams. Outcome models use the newest survey with observed outcomes; forecasts require sufficient survey history and existing validation checks.")
    st.write(f"Detailed reporting requires at least {MIN_TEAM_SIZE} respondents. Individual responses, employee risk scores, and raw exports are not available in this view.")
    st.write("Associations do not establish cause and effect. Survey nonresponse, small samples, and changes in team membership can affect interpretation. Use the results to guide team conversations.")


def tools(df):
    from src.tools.action_tools import resources_for, links_markdown, DISCLAIMER
    st.subheader("Team action resources", anchor=False)
    st.caption("Resources for the teams you manage. Chat and board-deck exports are not available in this view.")
    teams = team_scorecard(df, st.session_state.get("uploaded_analysis"))
    items = list(dict.fromkeys(teams["focus_item"])) if not teams.empty else []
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
            {"Overview": overview, "Act": act, "Predictions & Risk": predictions, "Tools": tools}[entry["title"]](df)
    except (ValueError, KeyError):
        st.info("This analysis is unavailable for the selected teams and survey history.")
