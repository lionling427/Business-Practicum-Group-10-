# PROCESS 1 – IMPORTS

import streamlit as st
import html
import math
import pandas as pd

from src.tools.ceo_brief import SMALL_POINTS, SMALL_SCORE

from src.tools.dashboard import (
    kpi_tiles,
    latest_responses,
    what_drives_results,
    where_we_stand,
)
from src.tools.analyst_catalog import AnalystContext, execute
from src.tools.financial import Assumptions
from src.tools.insights import analysis_frame
from src.tools.visualization import (
    SCOPE_COLUMNS,
    explain_overview,
    percentile_meter_chart,
    score_gauge_chart,
    trend_sparkline_chart,
)
from src.tools.waves import latest_wave, model_wave, wave_label
from src.layout import hidden, where
from src.ui import (
    analysis_runner,
    page_header,
    require_data,
)


# PROCESS 2 – HEADER

page_header(
    "Engagement overview",
    ":material/dashboard:",
    "Where engagement stands now, how it is changing, and what it is linked to.",
)

df, validation = require_data()

if not validation["is_valid"]:
    st.warning(
        f"The survey data has validation issues. See {where('app_pages/data_quality.py')} for details.",
        icon=":material/warning:",
    )
    st.stop()

now = wave_label(latest_wave(df))


# PROCESS 3 – HEADLINE TILES (LATEST SURVEY)

overview_context = AnalystContext(
    df=df, analysis=st.session_state.get("uploaded_analysis"),
    change=st.session_state.get("change_analysis"),
    assumptions=st.session_state.get("assumptions") or
        Assumptions(headcount=len(analysis_frame(df))),
    user_id=st.session_state.get("user_id", ""), role=st.session_state.get("role", ""),
    upload_signature=st.session_state.get("upload_signature", ""),
    scope_signature=st.session_state.get("scope_signature", ""),
    health_report=st.session_state.get("health_report"))

if not hidden("overview.tiles"):     # off when the CEO brief above already shows them

    st.subheader(
        f"Latest survey · {now} · {latest_responses(df):,} people",
        anchor=False,
    )

    tiles = kpi_tiles(df)

    # Fixed grid so every tile has the same width.
    for tile, column in zip(tiles, st.columns(len(tiles))):

        # Changes too small to matter read "About the same", not a red or green arrow.
        small = tile["delta"] is not None and abs(tile["delta"]) < (
            SMALL_POINTS if "%" in tile["value"] else SMALL_SCORE)

        with column:

            st.metric(
                tile["label"],
                tile["value"],
                delta="About the same" if small else tile["delta"],   # neutral for tiny changes
                delta_color="off" if small else "inverse" if tile["inverse"] else "normal",
                delta_arrow="off" if small else "auto",
                delta_description=(f"{tile['as_of']}, vs. the survey before" if tile.get("as_of")
                                   else "vs. last survey")
                if tile["delta"] is not None and not small else tile.get("as_of"),
                chart_data=tile["trend"],
                chart_type="line",
                help=tile["help"],
                border=True,
            )


# PROCESS 4 – SCORECARD (COMPANY, DEPARTMENT OR TEAM)

with st.container(border=True):

    title_col, scope_col, value_col = st.columns(
        [1.2, 1.3, 1.5],
        vertical_alignment="bottom",
    )

    title_col.subheader("Scorecard", anchor=False)

    scope = scope_col.segmented_control(
        "View",
        options=[None] + [c for c in SCOPE_COLUMNS if c in df.columns],
        format_func=lambda x: "Company" if x is None else SCOPE_COLUMNS[x],
        default=None,
        key="overview_scope",
        label_visibility="collapsed",
    )

    value = None
    if scope is not None:
        value = value_col.selectbox(
            SCOPE_COLUMNS[scope],
            options=sorted(df[scope].dropna().unique()),
            key=f"overview_value_{scope}",
            label_visibility="collapsed",
        )

    scorecard_result = execute(overview_context, "overview_scorecard",
                               {"scope": scope, "id": value})
    if scorecard_result["availability"] == "suppressed":
        st.info(scorecard_result["values"]["reason"], icon=":material/visibility_off:")
        card = None
    else:
        card = scorecard_result["values"]
        card["trend"] = pd.DataFrame(scorecard_result["rows"])

    if card is not None:

        ranked = card["percentile"] is not None
        columns = st.columns(3 if ranked else 2, gap="large")

        with columns[0]:

            st.markdown(f"**{card['title']}**")

            st.altair_chart(
                score_gauge_chart(
                    card["current"],
                    card["company_current"] if card["scope"] else None,
                ),
                width="content",
                alt=f"Average Q12 score {card['current']:.2f} out of 5",
            )

            st.caption(
                f"Average Q12 score (1–5) · {card['employees']:,} people"
                + (f" · gray ring = company {card['company_current']:.2f}"
                   if card["scope"] else "")
            )

        with columns[1]:

            if card["delta"] is not None:
                st.metric(
                    f"Change since {card['period_name']} {card['previous_period']}",
                    "About the same" if abs(card["delta"]) < SMALL_SCORE
                    else f"{card['delta']:+.2f} points",
                )
            else:
                st.metric("Average Q12 score", f"{card['current']:.2f}")

            if len(card["trend"]) >= 2:
                st.altair_chart(
                    trend_sparkline_chart(card["trend"], card["period_name"]),
                    width="stretch",
                    alt="Average Q12 score in each survey",
                )
            else:
                st.caption("Only one survey so far, so there is no trend yet.")

        if ranked:

            with columns[2]:

                unit = SCOPE_COLUMNS[card["scope"]].lower()

                st.metric(
                    "Rank in your organization",
                    f"{card['percentile_label']} percentile",
                    help=f"Higher than {card['percentile']}% of the other {unit}s. "
                    "Compared inside your organization, not with an external benchmark.",
                )

                st.altair_chart(
                    percentile_meter_chart(
                        card["percentile"],
                        f"Higher than {card['percentile']}% of {unit}s",
                    ),
                    width="stretch",
                    alt=f"Percentile rank {card['percentile_label']}",
                )

                st.caption(f"Out of {card['n_peers']} {unit}s.")

        st.markdown(explain_overview(card))


# PROCESS 5 – KEY FINDINGS

if hidden("overview.key_findings"):
    st.stop()  # last section: switched off in src/layout.py

analysis = st.session_state.get("uploaded_analysis")
drivers = what_drives_results(analysis, df)

with st.container(border=True):

    st.subheader("Key findings", anchor=False)

    stand_col, drive_col = st.columns(2, gap="large")

    with stand_col:

        st.markdown(f"**:material/place: Where we stand · {now}**")
        st.markdown("\n".join(f"- {point}" for point in where_we_stand(df)))

    with drive_col:

        st.markdown("**:material/query_stats: What drives results**")

        if drivers:

            st.markdown(
                "\n".join(
                    f"- **{driver['outcome']}:** {driver['headline']}"
                    for driver in drivers
                )
            )

            st.caption(
                f"Strongest verified link per outcome, from {wave_label(model_wave(df))}. "
                "Associations, not proof of cause and effect."
            )

        elif analysis is not None:

            st.caption("No engagement question passed all checks for any outcome.")

        else:

            st.caption("Add turnover, absence or performance data to see what drives results.")

    if drivers:
        st.info(
            f"Next: open {where('app_pages/recommendations.py')} for a plan for each team, "
            f"or {where('app_pages/teams.py')} to see where to listen first.",
            icon=":material/arrow_forward:",
        )

if analysis is None:
    analysis_runner(df, key="run_analysis_overview")
