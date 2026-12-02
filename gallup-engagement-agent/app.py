# PROCESS 1 – IMPORTS
#
# Entry point: page config, the shared sidebar (data upload), and top
# navigation. Each report page lives in app_pages/.

import streamlit as st
from pathlib import Path
from uuid import uuid4

from src.auth import ALL_MY_TEAMS, MANAGER, authenticate, authorized_teams, scoped_frame
from src.tools.data_ingestion import (
    normalize_columns,
    read_uploaded_file,
    upload_fingerprint,
    validate_uploaded_data,
)
from src.tools.agent_context import fact_sheet
from src.tools.agent_dialogue import DECK_MANIFEST_KEY, capture_deck_manifest
from src.tools.financial import data_assumptions
from src.tools.health_check import OUTCOMES, check_upload
from src.tools.longitudinal import derive_wave
from src.tools.team_followups import HANDOFF_KEY
from src.tools.view_handoff import VIEW_STATE_KEY
from src.hub import build_pages, reset_view_state
from src.layout import APP_NAME, LOGO, LOGO_ICON
from src.ui import OUTCOME_LEVEL, run_statistical_analysis, sidebar_help


# PROCESS 2 – PAGE CONFIGURATION

st.set_page_config(
    page_title=APP_NAME,
    page_icon=LOGO_ICON,
    layout="wide",
)

# Login precedes every data and navigation path. Identity changes discard all
# upload, chat, analysis and page state from the previous account.
if not st.session_state.get("authenticated", False):
    # Register only a hidden login destination on this run. Streamlit then
    # clears the previous account's sidebar navigation after logout.
    st.navigation([st.Page(lambda: None, title="Sign in", default=True)],
                  position="hidden")
    st.markdown("""
        <style>
        section[data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapsedControl"] { display: none !important; }
        [class*="st-key-login_brand"] {
            max-width: 338px;
            margin-inline: auto;
        }
        [data-testid="stForm"] > [data-testid="stVerticalBlock"] {
            gap: 6px;
        }
        </style>
    """, unsafe_allow_html=True)
    with st.container(horizontal_alignment="center"):
        with st.form("login_form", width=440):
            with st.container(key="login_brand"):
                st.image(Path(__file__).parent / "assets" / "engagai_logo_login.svg",
                         width="stretch", alt="EngagAI — Engagement Intelligence")
            user_id = st.text_input("User ID")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in")
            if submitted:
                identity = authenticate(user_id, password)
                if identity is None:
                    st.error("The User ID or password is incorrect.")
                else:
                    st.session_state.clear()
                    st.session_state.update(identity)
                    st.session_state["authenticated"] = True
                    st.session_state["authorized_team_ids"] = ()
                    st.session_state["selected_manager_scope"] = ALL_MY_TEAMS
                    st.rerun()
    st.stop()

# Brand: full logo in the sidebar, the icon when the sidebar is collapsed.
st.logo(LOGO, size="large", icon_image=LOGO_ICON)


# PROCESS 3 – SIDEBAR: DATA SOURCE

SESSION_DATA_KEYS = [
    "uploaded_data",
    "uploaded_raw",
    "health_report",
    "uploaded_validation",
    "uploaded_analysis",
    "change_analysis",
    "trap_checks",
    "audit_result",
    "analysis_error",
    "audit_sign_off",
    "saved_scenarios",
    "saved_scenarios_binding",
    "survival_results",
    "strengths_cache",
    "active_strengths",
    "active_strengths_source",
    "active_strengths_identity",
    "agent_context_cache",
    "uploaded_name",
    "upload_signature",
    "upload_identity",
    "ask_ai_dialogue",
    "messages",
    "pending_question",
    "_team_chat_binding",
    "coach_notes",
    "assumptions",
    "salary_source",
    "agent_fact_sheet",
    "as_salary",
    "as_replace",
    "as_point",
    "as_headcount",
    "as_currency",
    "scope_signature",
    HANDOFF_KEY,
    VIEW_STATE_KEY,
]


def clear_removed_upload():
    """Clear data only when the user removes the file from the uploader."""
    if st.session_state.get("data_file") is None:
        capture_deck_manifest(st.session_state)
        for key in SESSION_DATA_KEYS:
            st.session_state.pop(key, None)
        st.session_state.pop("base_upload", None)
        st.session_state["authorized_team_ids"] = ()


with st.sidebar:

    st.caption(st.session_state.get("manager_id") or st.session_state["user_id"])
    if st.button("Sign out"):
        st.session_state.clear()
        st.rerun()

    st.markdown(
        "### EngagAI"
    )

    st.caption(
        "Engagement intelligence for leaders: Q12 and business outcomes"
    )

    uploaded_file = st.file_uploader(
        "Survey data",
        type=["csv", "xlsx"],
        help="CSV or Excel, one row per employee, with Q01–Q12 answers (1–5).",
        key="data_file",
        on_change=clear_removed_upload,
    )

    if uploaded_file is None:

        # Streamlit can briefly return None during callable-page navigation.
        if "base_upload" not in st.session_state:
            for key in SESSION_DATA_KEYS:
                st.session_state.pop(key, None)
            st.session_state.pop("base_upload", None)
            st.session_state["authorized_team_ids"] = ()

    else:

        try:

            upload_signature = (
                f"{uploaded_file.name}:"
                f"{getattr(uploaded_file, 'size', 0)}:"
                f"{upload_fingerprint(uploaded_file)}"
            )

            # Read once per upload; build a separate authorized context for
            # each Manager scope before any analysis is produced.
            new_upload = st.session_state.get("upload_signature") != upload_signature
            if new_upload:
                if st.session_state.get("upload_signature"):
                    capture_deck_manifest(st.session_state)

                # Files with survey dates but no wave column get one wave
                # per survey year, so trends and models agree on periods.
                uploaded_df = derive_wave(
                    normalize_columns(read_uploaded_file(uploaded_file))
                )
                st.session_state["base_upload"] = uploaded_df

                for key in SESSION_DATA_KEYS:
                    st.session_state.pop(key, None)
                if st.session_state["role"] == MANAGER:
                    st.session_state["selected_manager_scope"] = ALL_MY_TEAMS

            uploaded_df = st.session_state["base_upload"]
            if st.session_state["role"] == MANAGER:
                teams = authorized_teams(uploaded_df, st.session_state["manager_id"])
                st.session_state["authorized_team_ids"] = teams
                if not teams:
                    st.session_state["uploaded_data"] = None
                    st.error("No teams are associated with this Manager ID in the uploaded dataset.")
                    st.stop()
                choices = [ALL_MY_TEAMS, *teams]
                if new_upload and len(teams) == 1:
                    st.session_state["selected_manager_scope"] = teams[0]
                if st.session_state.get("selected_manager_scope") not in choices:
                    st.session_state["selected_manager_scope"] = ALL_MY_TEAMS
                selected = st.selectbox("Team", choices, key="selected_manager_scope")
                effective = scoped_frame(uploaded_df, st.session_state["manager_id"],
                                         teams, selected)
            else:
                effective = uploaded_df
                selected = "full"

            scope_signature = f"{upload_signature}:{st.session_state['user_id']}:{selected}"
            if st.session_state.get("scope_signature") != scope_signature:
                if not new_upload:
                    st.session_state.pop(DECK_MANIFEST_KEY, None)
                for key in SESSION_DATA_KEYS:
                    st.session_state.pop(key, None)
                for key in ("messages", "pending_question", "example_pills", "watchlist_table",
                            "watch_department", "forecast_scope", "risk_group",
                            "manager_ask_ai_examples", "manager_ask_ai_pending",
                            "deck_slide_to_update",
                            "deck_update_artifact"):
                    st.session_state.pop(key, None)

                # Data health: errors stop the analysis; an outcome whose data
                # is wrong (e.g. measured before the survey) is removed from
                # every page, while the raw upload stays for the Data page.
                report = check_upload(effective, uploaded_file.name)
                blocked = report["summary"]["blocked_outcomes"]
                usable = effective.drop(columns=[
                    column
                    for outcome, (column, _) in OUTCOMES.items()
                    if outcome in blocked and column in effective.columns
                ])

                st.session_state["uploaded_raw"] = effective
                st.session_state["health_report"] = report
                st.session_state["uploaded_data"] = usable
                st.session_state["uploaded_validation"] = (
                    validate_uploaded_data(usable)
                )
                st.session_state["uploaded_name"] = uploaded_file.name
                st.session_state["upload_signature"] = upload_signature
                st.session_state["scope_signature"] = scope_signature

                # Cost assumptions start from the data (average salary when the
                # file has a salary column), so every page uses the same numbers.
                assumptions, salary_source = data_assumptions(usable)
                st.session_state["assumptions"] = assumptions
                st.session_state["salary_source"] = salary_source

                # Run the analysis once now (well under a second), so every
                # page opens with results instead of a "run" step.
                if (st.session_state["uploaded_validation"]["capabilities"]["level"]
                        == OUTCOME_LEVEL and "all" not in blocked):
                    with st.spinner("Finding what drives your results..."):
                        try:
                            run_statistical_analysis()
                        except Exception as exc:          # shown on the pages
                            st.session_state["analysis_error"] = str(exc)

                # The Manager Tools page is provisional; do not build a broad
                # fact sheet until its role-specific context is defined.
                if st.session_state["role"] != MANAGER:
                    with st.spinner("Preparing the verified results for Ask AI..."):
                        try:
                            st.session_state["agent_fact_sheet"] = {
                                "key": repr(st.session_state.get("assumptions")),
                                "sheet": fact_sheet(
                                    usable, st.session_state.get("uploaded_analysis"),
                                    None, st.session_state.get("assumptions")),
                            }
                        except Exception:                     # Ask AI builds it on demand
                            st.session_state.pop("agent_fact_sheet", None)

            validation = st.session_state["uploaded_validation"]
            health = st.session_state["health_report"]["summary"]

            if "all" in health["blocked_outcomes"]:

                st.badge(
                    "Analysis stopped: data errors",
                    icon=":material/block:",
                    color="red",
                )

            elif health["blocked_outcomes"]:

                st.badge(
                    "Some outcomes blocked",
                    icon=":material/warning:",
                    color="orange",
                )

            elif validation["is_valid"]:

                st.badge(
                    "Data loaded",
                    icon=":material/check_circle:",
                    color="green",
                )

            else:

                st.badge(
                    "Check data quality",
                    icon=":material/warning:",
                    color="orange",
                )

        except Exception as exc:

            for key in SESSION_DATA_KEYS:
                st.session_state.pop(key, None)

            st.error("The uploaded file could not be processed.")
            st.caption(f"Technical detail: {exc}")

    with st.expander(
        "About this report",
        icon=":material/info:",
    ):

        st.markdown(
            "This AI agent helps HR and business leaders understand how "
            "Q12 engagement factors relate to **voluntary turnover**, "
            "**absenteeism** and **performance**.\n\n"
            "1. Statistical models calculate the evidence.\n"
            "2. Data-health and robustness checks validate it.\n"
            "3. The AI explains verified results in business language."
        )

        st.caption(
            "The agent reports associations, not causal relationships."
        )


# PROCESS 4 – NAVIGATION
#
# The layout (which pages, in which group, which views are combined) lives in
# src/layout.py. Edit that file to move, merge or hide pages.

if st.session_state.get("uploaded_data") is not None and not st.session_state.get("upload_identity"):
    st.session_state["upload_identity"] = uuid4().hex

pages, pages_by_file = build_pages(st.session_state["role"])
st.session_state["_ask_ai_nav_page"] = pages_by_file.get("app_pages/agent.py")

navigation = st.navigation(
    pages,
    position="sidebar",
    expanded=True,
)

if st.session_state["role"] != MANAGER:
    sidebar_help(pages_by_file)   # needs the pages registered above
reset_view_state()            # every page starts with its own title
navigation.run()
