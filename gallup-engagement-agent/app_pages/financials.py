# PROCESS 1 – IMPORTS

import altair as alt
import pandas as pd
import streamlit as st
from dataclasses import replace

from src.tools.financial import (
    Assumptions,
    excess_cost_chart,
    explain_where_money,
    md,
    money,
    team_excess_cost,
)
from src.tools.insights import analysis_frame
from src.tools.analyst_catalog import AnalystContext, execute
from src.tools.waves import model_wave, wave_label
from src.tools.priorities import (
    PRIORITY_MEANING,
    explain_priorities,
    priority_chart,
    priority_matrix,
    recommended_program,
)
from src.ui import (
    OUTCOME_LEVEL,
    analysis_runner,
    how_to_read,
    page_header,
    require_data,
    story_box,
    trap_checks,
)


# PROCESS 2 – HEADER

page_header(
    "Financial impact",
    ":material/payments:",
    "What turnover and absence cost today, and what engagement improvements backed by "
    "your data could be worth.",
)

df, validation = require_data()

if validation["capabilities"]["level"] != OUTCOME_LEVEL:
    st.info(
        "Financial impact needs business outcomes (turnover, absence or performance) "
        "in the uploaded data.",
        icon=":material/info:",
    )
    st.stop()

observed_wave = model_wave(df)
wave_rows = df[df["wave"] == observed_wave] if "wave" in df.columns else df
partial = []
for label, column in (("turnover", "left_voluntarily_12m"),
                      ("absence", "unplanned_absence_days_6m")):
    if column in wave_rows and wave_rows[column].notna().any():
        coverage = wave_rows[column].notna().mean()
        if coverage < 1:
            partial.append(f"{label} {coverage:.0%}")
if partial:
    st.caption(
        f"Outcome coverage in {wave_label(observed_wave)} is partial "
        f"({', '.join(partial)}). Cost estimates use observed outcomes; pending rows "
        "are not counted as zero."
    )

sample = len(analysis_frame(df))
assumptions = st.session_state.get("assumptions") or Assumptions(headcount=sample)
c = assumptions.currency


# PROCESS 3 – ASSUMPTIONS: ONE LINE + EDIT POPOVER
#
# Changes apply at once (no Apply button), so the absence-day cost follows the
# salary while you type. Every page reads the same st.session_state["assumptions"].

_, edit_col = st.columns([4, 1], vertical_alignment="center")

with edit_col.popover("Edit assumptions", icon=":material/edit:", width="stretch"):

    avg_salary = st.number_input(
        f"Average salary per year ({c})", min_value=0.0,
        value=float(assumptions.avg_salary), step=1000.0, format="%.0f", key="as_salary")
    st.caption(md(st.session_state.get("salary_source")
                  or "Placeholder: replace it with your organization's average salary."))

    replacement_pct = st.slider(
        "Cost to replace one leaver (% of salary)", min_value=10, max_value=200,
        value=int(round(assumptions.replacement_cost_pct * 100)), step=5, key="as_replace",
        help="Recruiting, onboarding and lost output. Studies often put it at 50–200%.")

    # The slider is rebuilt whenever the salary changes (its key includes the
    # salary), so its default and its range move with the salary at once.
    auto_day = max(1, int(round(avg_salary / 260)))
    same_salary = abs(avg_salary - assumptions.avg_salary) < 0.5
    day_cost = st.slider(
        f"Cost of one unplanned absence day ({c})",
        min_value=1, max_value=max(1000, auto_day * 3),
        value=int(round(assumptions.day_cost)) if same_salary else auto_day,
        step=1, key=f"as_day_{int(avg_salary)}",
        help="Use the arrow keys to move it one dollar at a time.")
    st.caption(md(f"Default: average salary ÷ 260 workdays = {money(auto_day, c)} a day."))

    point_value = st.number_input(
        "Value of +1 performance point, per person per year (0 = leave out)",
        min_value=0.0, value=float(assumptions.value_per_rating_point),
        step=500.0, format="%.0f", key="as_point")
    headcount = st.number_input(
        "Company headcount", min_value=1,
        value=int(assumptions.headcount or sample), step=100, key="as_headcount",
        help=f"The survey sample has {sample:,} people; results scale to this number.")
    currency = st.selectbox(
        "Currency symbol", options=["$", "€", "£", "Rp", "¥"],
        index=["$", "€", "£", "Rp", "¥"].index(assumptions.currency), key="as_currency")

    updated = Assumptions(
        avg_salary=avg_salary,
        replacement_cost_pct=replacement_pct / 100,
        absence_day_cost=None if day_cost == auto_day else float(day_cost),
        value_per_rating_point=point_value,
        headcount=int(headcount),
        currency=currency,
    )
    if updated != assumptions:
        st.session_state["assumptions"] = assumptions = updated
        c = assumptions.currency



# PROCESS 4 – WHAT IT COSTS TODAY

financial_context = AnalystContext(
    df=df, analysis=st.session_state.get("uploaded_analysis"),
    change=st.session_state.get("change_analysis"), assumptions=assumptions,
    user_id=st.session_state.get("user_id", ""), role=st.session_state.get("role", ""),
    upload_signature=st.session_state.get("upload_signature", ""),
    scope_signature=st.session_state.get("scope_signature", ""),
    health_report=st.session_state.get("health_report"))
cost_result = execute(financial_context, "financial_receipt", {"measure": "total_people_cost"})
costs = cost_result["values"]["all_costs"]

st.subheader("What it costs today", anchor=False)

today = [("People cost at stake", money(costs["total_cost"], c)
          if cost_result["availability"] in {"available", "partial"} else "Unavailable",
          "Voluntary turnover + unplanned absence, per year.")]
if cost_result["availability"] == "partial":
    st.caption("This cost includes only observed outcome measures available in the current model survey.")
if "turnover_cost" in costs:
    today.append(("Voluntary turnover", money(costs["turnover_cost"], c),
                  md(f"About {costs['leavers']:,.0f} leavers a year × "
                     f"{money(assumptions.cost_per_leaver, c)} each.")))
if "absence_cost" in costs:
    today.append(("Unplanned absence", money(costs["absence_cost"], c),
                  md(f"About {costs['absence_days']:,.0f} days a year × "
                     f"{money(assumptions.day_cost, c)} a day.")))

for (label, value, help_text), column in zip(today, st.columns(len(today))):
    column.metric(label, value, help=help_text, border=True)

# Which department carries the biggest share of each cost.
department_result = execute(financial_context, "financial_receipt", {"measure": "department_costs"})
department_rows = list(department_result["rows"])
department_count = department_result["values"]["department_count"]
while len(department_rows) < department_count:
    next_result = execute(financial_context, "financial_receipt",
                          {"measure": "department_costs", "offset": len(department_rows)})
    if not next_result["rows"]:
        break
    department_rows.extend(next_result["rows"])
by_dept = pd.DataFrame(department_rows)

if not by_dept.empty and by_dept["total_cost"].sum() > 0:

    with st.container(border=True):

        st.markdown("**Which department carries the biggest share of the cost**")

        departments = sorted(by_dept["department"].tolist())
        charts = [(cost, title) for cost, title in (
            ("turnover_cost", "Voluntary turnover"), ("absence_cost", "Unplanned absence"),
            ("total_cost", "Total people cost"))]

        def rank_word(rank):
            words = {1: "highest", 2: "second-highest", 3: "third-highest"}
            if rank in words:
                return words[rank]
            suffix = "th" if 10 <= rank % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(rank % 10, "th")
            return f"{rank}{suffix}-highest"

        def update_filter(prefix, action, department=None):
            selection_key = f"{prefix}_selection"
            default_key = f"{prefix}_default"
            all_key = f"{prefix}_all"
            if action == "default" and st.session_state[default_key]:
                chosen = []
            elif action == "all":
                chosen = departments.copy() if st.session_state[all_key] else []
            else:
                chosen = [name for name in departments
                          if st.session_state[f"{prefix}_dept_{name}"]]
            st.session_state[selection_key] = chosen
            st.session_state[default_key] = not chosen
            st.session_state[all_key] = bool(chosen) and len(chosen) == len(departments)
            for name in departments:
                st.session_state[f"{prefix}_dept_{name}"] = name in chosen

        for (cost, title), column in zip(charts, st.columns(len(charts), gap="large")):
            prefix = f"fin_chart_{cost}"
            selection_key = f"{prefix}_selection"
            roster_key = f"{prefix}_roster"
            if st.session_state.get(roster_key) != tuple(departments):
                st.session_state[roster_key] = tuple(departments)
                st.session_state[selection_key] = []
                st.session_state[f"{prefix}_default"] = True
                st.session_state[f"{prefix}_all"] = False
                for name in departments:
                    st.session_state[f"{prefix}_dept_{name}"] = False
            chosen = st.session_state[selection_key]
            data = by_dept[["department", cost]].rename(columns={cost: "value"})
            data = data.sort_values(["value", "department"], ascending=[False, True]).reset_index(drop=True)
            measure_total = data["value"].sum()
            data["share"] = data["value"] / measure_total if measure_total else 0.0
            data["rank"] = data.index + 1
            data["label"] = data["value"].map(lambda v: money(v, c))
            shown = data[data["department"].isin(chosen)].copy() if chosen else data.head(3).copy()
            shown["leading"] = False
            shown.loc[shown.index[0], "leading"] = True
            order = shown["department"].tolist()
            lead = shown.iloc[0]
            if not chosen:
                description = "Top 3 departments with highest cost"
            elif len(chosen) == 1:
                description = (f"{lead['department']} has the {rank_word(int(lead['rank']))} "
                               f"cost, accounting for {lead['share']:.0%} of cost.")
            else:
                description = (f"Selected departments account for {shown['share'].sum():.0%} "
                               f"of cost. {lead['department']} is highest among them and "
                               f"ranks {rank_word(int(lead['rank'])).replace('-highest', '')} overall.")

            with column:
                title_col, filter_col = st.columns([3, 1.35], vertical_alignment="center", gap="small")
                title_col.markdown(f"<span style='white-space:nowrap;font-weight:600'>{title}</span>",
                                   unsafe_allow_html=True)
                with filter_col.popover("Filter", width="content"):
                    st.html("<style>div[class*='st-key-fin_chart_'] input[type='checkbox']"
                            "{accent-color:#5B8C6A}</style>")
                    st.checkbox("Default", key=f"{prefix}_default",
                                on_change=update_filter, args=(prefix, "default"))
                    st.checkbox("Select all", key=f"{prefix}_all",
                                on_change=update_filter, args=(prefix, "all"))
                    for name in departments:
                        st.checkbox(name, key=f"{prefix}_dept_{name}",
                                    on_change=update_filter, args=(prefix, "department", name))
                st.caption(description)
                x = alt.X("value:Q", scale=alt.Scale(domain=[0, max(float(shown["value"].max()) * 1.25, 1)], nice=False),
                          axis=alt.Axis(title=None, grid=True, gridColor="#D8D5CF", gridWidth=0.5,
                                        domain=False, tickSize=0, format="~s"))
                y = alt.Y("department:N", sort=order,
                          axis=alt.Axis(title=None, grid=False, domain=False, tickSize=0,
                                        labelLimit=160))
                base = alt.Chart(shown).encode(
                    x=x, y=y,
                    tooltip=[alt.Tooltip("department:N", title="Department"),
                             alt.Tooltip("label:N", title="Per year"),
                             alt.Tooltip("value:Q", title=f"Precise cost ({c})", format=",.2f"),
                             alt.Tooltip("share:Q", title="Share", format=".0%"),
                             alt.Tooltip("rank:Q", title="Overall rank", format=".0f")],
                )
                bars = base.mark_bar(size=28).encode(
                    color=alt.condition("datum.leading", alt.value("#8C2A3A"), alt.value("#B9B1A8")))
                red_value = base.transform_filter(alt.datum.leading).mark_text(
                    align="right", dx=-7, color="white", fontWeight="bold", fontSize=11).encode(text="label:N")
                gray_value = base.transform_filter(~alt.datum.leading).mark_text(
                    align="right", dx=-7, color="black", fontSize=11).encode(text="label:N")
                red_share = base.transform_filter(alt.datum.leading).mark_text(
                    align="left", dx=6, color="#8C2A3A", fontWeight="bold", fontSize=11
                ).encode(text=alt.Text("share:Q", format=".0%"))
                st.altair_chart(
                    (bars + red_value + gray_value + red_share).properties(
                        height=max(150, len(shown) * 43)).configure_view(stroke=None),
                    width="stretch", alt=f"{title} cost by department")

        _, instruction_col, _ = st.columns([1, 3, 1])
        instruction_col.caption("Hover over each chart for additional features")


# PROCESS 5 – THE RECOMMENDED PROGRAM: WHAT IT IS WORTH
#
# One program, valued once, with a likely range. The same figure is used on the
# Executive summary, in the action story and report pack, and as the starting
# point of the Scenarios tab (priorities.recommended_program).

analysis = analysis_runner(df, key="run_analysis_financials")

if analysis is not None:

    # Every priced question, in the same order as "Where to act" on the Strategy
    # page. #1 is the recommended program; the others can be picked to compare.
    scenario_result = execute(
        replace(financial_context, analysis=analysis, traps=trap_checks(df)),
        "financial_scenario", {})
    ranked = pd.DataFrame(scenario_result["rows"])
    if not ranked.empty:
        ranked = ranked[ranked["yearly_value"] > 0].reset_index(drop=True)
    ranges = scenario_result["values"]["ranges"]

    with st.container(border=True):

        if ranked.empty:
            st.subheader("Fix first", anchor=False)
            st.caption(scenario_result["verdict"] if scenario_result["availability"] == "zero_matches"
                       else "No verified driver is available to value yet.")
        else:
            # The question picker sits inside the title:
            #   If we fix [Q04 Recognition ▾], what is it worth?
            # Options follow the "Where to act" order on the Strategy page.
            title_style = "font-size:1.2rem;font-weight:600;white-space:nowrap"
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.markdown(f"<span style='{title_style}'>If we fix</span>",
                            unsafe_allow_html=True, width="content")
                pick = st.selectbox(
                    "Question to fix", list(ranked.index), key="fin_fix_pick",
                    format_func=lambda i: f"{ranked.loc[i, 'item']} {ranked.loc[i, 'label']}",
                    label_visibility="collapsed", width=260)
                st.markdown(f"<span style='{title_style}'>, what is it worth?</span>",
                            unsafe_allow_html=True, width="content")
            row = ranked.loc[pick]
            value = float(row["yearly_value"])
            low, high = ranges.get(row["item"], (value, value))

            if pick == 0:
                lead = (f"Of the 12 engagement questions, improving **{row['label']}** is worth "
                        f"the most: if the {row['people_below']:,.0f} employees who score it "
                        "1–3 move up one point.")
            else:
                lead = (f"**{row['label']}** ranks #{pick + 1} of the questions with a verified "
                        f"link ({row['priority']}): this is its value if the "
                        f"{row['people_below']:,.0f} employees who score it 1–3 move up one "
                        "point.")
            st.markdown(md(lead))

            share = value / costs["total_cost"] if costs["total_cost"] else 0
            tiles = [
                ("We can save per year", money(value, c),
                 md(f"{money(low, c)}–{money(high, c)} likely")),
                ("Cuts today's people cost by", f"{share:.0%}",
                 md(f"of {money(costs['total_cost'], c)} a year")),
            ]
            if row["avoided_leavers"] > 0:
                tiles.append(("Since fewer people leave each year",
                              f"{row['avoided_leavers']:,.0f}",
                              md(f"× {money(assumptions.cost_per_leaver, c)} each")))
            if row["avoided_absence_days"] > 0:
                tiles.append(("Fewer absence days a year", f"{row['avoided_absence_days']:,.0f}",
                              md(f"× {money(assumptions.day_cost, c)} a day")))
            if row["performance_value"] > 0:
                tiles.append(("From higher performance", money(row["performance_value"], c),
                              f"{row['rating_points']:,.0f} rating points"))

            for (label, val, detail), column in zip(tiles, st.columns(len(tiles))):
                column.metric(label, val, delta=detail, delta_color="off",
                              delta_arrow="off", border=True)



# PROCESS 6 – ALL TEAMS (SEARCH BY TEAM OR DEPARTMENT)

teams = (team_excess_cost(df, assumptions)
         if cost_result["availability"] in {"available", "partial"} else pd.DataFrame())

if not teams.empty:

    with st.container(border=True):

        st.subheader("All teams", anchor=False)
        st.caption("Each team's extra yearly cost: what its turnover and absence cost above "
                   "what the company rate would give for a team of its size. Descriptive "
                   "only: it shows where the extra cost is, not why.")

        search_col, dept_col = st.columns([2, 2], vertical_alignment="bottom")
        search = search_col.text_input(
            "Search a team or department", placeholder="e.g. T002530 or Sales",
            key="fin_team_search", icon=":material/search:")
        departments = sorted(teams["department"].dropna().unique()) \
            if "department" in teams.columns else []
        chosen = dept_col.multiselect("Departments", departments, key="fin_team_depts",
                                      placeholder="All departments")

        shown = teams
        if chosen:
            shown = shown[shown["department"].isin(chosen)]
        if search.strip():
            text = search.strip().lower()
            match = shown["team_id"].astype(str).str.lower().str.contains(text, regex=False)
            if "department" in shown.columns:
                match |= shown["department"].astype(str).str.lower().str.contains(text,
                                                                                 regex=False)
            shown = shown[match]

        st.caption(f"{len(shown):,} of {len(teams):,} teams")
        if shown.empty:
            st.info("No team matches this search.", icon=":material/search_off:")
        else:
            st.dataframe(
                shown.round({col: 0 for col in shown.columns if "cost" in col}),
                hide_index=True,
                width="stretch",
                column_config={
                    "team_id": "Team",
                    "department": "Department",
                    "people": st.column_config.NumberColumn("People", format="%d"),
                    "turnover_rate": st.column_config.NumberColumn("Turnover", format="percent"),
                    "absence_days": st.column_config.NumberColumn(
                        "Absence days (6 mo.)", format="%.1f"),
                    "excess_turnover_cost": st.column_config.NumberColumn(
                        f"Extra turnover cost ({c})", format="localized"),
                    "excess_absence_cost": st.column_config.NumberColumn(
                        f"Extra absence cost ({c})", format="localized"),
                    "excess_cost": st.column_config.NumberColumn(
                        f"Extra cost, total ({c})", format="localized"),
                },
                alt="Extra yearly turnover and absence cost for every team",
            )
