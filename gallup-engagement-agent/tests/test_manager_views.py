from streamlit.testing.v1 import AppTest


def manager_page(title, count=8, selected="All my teams", multiple=False,
                 health_report=None):
    import pandas as pd
    import streamlit as st
    from src.manager_views import render
    from src.tools.data_ingestion import validate_uploaded_data
    rows = [{"employee_id": f"E{i}", "team_id": "T0", "manager_id": "M000004",
             "wave": wave, "responded": 1,
             **{f"Q{q:02d}": 2 + (i + q + wave) % 4 for q in range(1, 13)}}
            for wave in (1, 2, 3) for i in range(count)]
    df = pd.DataFrame(rows)
    if multiple:
        other = df.assign(team_id="T1", employee_id=df.employee_id + "-other")
        df = pd.concat([df, other], ignore_index=True)
    if selected != "All my teams":
        df = df[df.team_id.eq(selected)]
    st.session_state.update(authenticated=True, role="MANAGER", manager_id="M000004",
                            selected_manager_scope=selected, uploaded_data=df,
                            uploaded_validation=validate_uploaded_data(df))
    if health_report is not None:
        st.session_state["health_report"] = health_report
    render({"title": title, "icon": ":material/groups:"})


def test_manager_pages_render_aggregates_only():
    for title in ("Overview", "Act", "Predictions", "Trust", "Tools"):
        at = AppTest.from_function(manager_page, args=(title,), default_timeout=30).run()
        assert not at.exception, [e.value for e in at.exception]
        if title == "Predictions":
            assert len(at.dataframe) == 1
        else:
            assert not at.dataframe
        if title == "Tools":
            assert at.get("download_button")
            assert all("PowerPoint" in button.label for button in at.get("download_button"))
            assert at.chat_input
            assert any(tab.label == "Ask AI" for tab in at.tabs)
            assert any(tab.label == "Board deck" for tab in at.tabs)
            assert not any(tab.label == "Resources" for tab in at.tabs)
        else:
            assert not at.get("download_button")
            assert not at.chat_input
        assert not at.segmented_control
        assert not any("unavailable for the selected" in e.value for e in at.info)
        if title == "Overview":
            assert len(at.metric) == 1
            assert at.metric[0].label == "Engaged employees"
            assert at.metric[0].value.endswith("%")
        if title == "Act":
            assert any(b.label == "Generate Manager Coaching Note" for b in at.button)


def test_manager_tools_has_chat_and_deck_without_resources():
    at = AppTest.from_function(
        manager_page, args=("Tools", 8, "T0"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.chat_input
    assert at.get("download_button")
    assert all("PowerPoint" in button.label for button in at.get("download_button"))
    labels = [tab.label for tab in at.tabs]
    assert labels == ["Ask AI", "Board deck"]
    assert not any("Team action resources" in item.value for item in at.subheader)
    assert "T0" in at.session_state["selected_manager_scope"]


def test_single_team_coach_and_privacy():
    at = AppTest.from_function(manager_page, args=("Act", 8, "T0"), default_timeout=30).run()
    assert not at.exception
    assert any(b.label == "Generate Manager Coaching Note" for b in at.button)
    assert not any("company" in m.value.lower() for m in at.markdown)
    for title in ("Overview", "Act", "Predictions", "Trust", "Tools"):
        at = AppTest.from_function(manager_page, args=(title, 4, "T0"), default_timeout=30).run()
        assert not at.exception
        if title == "Trust":
            assert any("reporting minimum is not met" in e.value for e in at.info)
            assert not at.metric and not at.expander
        else:
            assert any("minimum of 5" in e.value for e in at.info)
        assert not at.button


def test_multi_team_views_and_context_reset():
    for title in ("Overview", "Act", "Predictions", "Trust", "Tools"):
        for scope in ("All my teams", "T1"):
            at = AppTest.from_function(manager_page, args=(title, 8, scope, True), default_timeout=30).run()
            assert not at.exception
            assert not any("unavailable for the selected" in e.value for e in at.info)
            if title == "Overview":
                assert any(f"{16 if scope == 'All my teams' else 8} respondents" in m.value for m in at.markdown)
            if title == "Act" and scope == "T1":
                assert not any("T0" in m.value for m in at.markdown)
    from tests.test_auth import _login_manager, _survey
    at = _login_manager("M000004")
    at.file_uploader(key="data_file").upload("teams.csv", _survey(("M000004", "M000004")), "text/csv").run()
    for key in ("messages", "agent_fact_sheet", "coach_notes", "survival_results"):
        at.session_state[key] = {"stale": "previous team"}
    at.selectbox(key="selected_manager_scope").set_value("T1").run()
    assert not at.exception
    for key in ("messages", "agent_fact_sheet", "coach_notes", "survival_results"):
        assert key not in at.session_state


def test_manager_q12_scores_use_latest_reportable_items():
    import pandas as pd
    from src.manager_views import manager_q12_scores
    rows = []
    for wave in (1, 2):
        for i in range(6):
            rows.append({"employee_id": f"E{i}", "team_id": "T0", "manager_id": "M000004",
                         "wave": wave, "responded": 1,
                         **{f"Q{q:02d}": (1 if q == 1 and wave == 2 else 4)
                            for q in range(1, 13)}})
    rows[-1]["Q02"] = None
    rows[-2]["Q02"] = None
    scores = manager_q12_scores(pd.DataFrame(rows)).set_index("item")
    assert scores.loc["Q01", "value"] == 1
    assert scores.loc["Q03", "value"] == 4
    assert "Q02" not in scores.index
    assert scores.loc["Q01", "respondents"] == 6


def test_manager_coaching_note_can_collapse_and_reopen():
    at = AppTest.from_function(manager_page, args=("Act", 8, "T0"), default_timeout=30)
    at.session_state["coach_notes"] = {
        (None, "T0"): {"source": "deterministic", "text": "verified fallback"}
    }
    at.run()
    assert not at.exception
    assert at.session_state["manager_coach_expanded"]
    assert not at.button(key="manager_coach_toggle").disabled
    assert any("AI coaching note is temporarily unavailable" in i.value for i in at.info)
    assert not any("verified fallback" in m.value for m in at.markdown)
    at.button(key="manager_coach_toggle").click().run()
    assert not at.session_state["manager_coach_expanded"]
    assert not any("AI coaching note is temporarily unavailable" in i.value for i in at.info)
    at.button(key="manager_coach_toggle").click().run()
    assert at.session_state["manager_coach_expanded"]
    assert any("AI coaching note is temporarily unavailable" in i.value for i in at.info)
    assert not at.exception


def test_manager_accepted_ai_note_has_no_visible_brief():
    at = AppTest.from_function(manager_page, args=("Act", 8, "T0"), default_timeout=30)
    at.session_state["coach_notes"] = {
        (None, "T0"): {"source": "ai", "text": "Discuss this team's current focus."}
    }
    at.run()
    assert not at.exception
    assert any("Discuss this team's current focus." in m.value for m in at.markdown)
    assert not any(t.label == "Verified brief" for t in at.tabs)
    assert not any("AI coaching note is temporarily unavailable" in i.value for i in at.info)


def test_manager_change_table_uses_its_selected_waves():
    import pandas as pd
    from src.manager_views import manager_change_table, manager_change_interpretation
    from src.tools.longitudinal import item_change
    rows = [{"employee_id": f"E{i}", "team_id": "T0", "manager_id": "M000004",
             "wave": wave, "responded": 1,
             **{f"Q{q:02d}": wave + (i % 2) for q in range(1, 13)}}
            for wave in (1, 2, 3) for i in range(6)]
    frame = pd.DataFrame(rows)
    earlier = manager_change_table(frame, 1, 2, same_employees=True)
    later = manager_change_table(frame, 2, 3, same_employees=True)
    assert len(earlier) == len(later) == 12
    assert earlier.iloc[0]["Before"] == 1.5
    assert later.iloc[0]["Before"] == 2.5
    assert later.iloc[0]["Rose"] == 6
    assert later.iloc[0]["Fell"] == 0
    assert later.iloc[0]["Unchanged"] == 0
    everyone = item_change(frame, same_employees=False, before=2, after=3)
    same = item_change(frame, same_employees=True, before=2, after=3)
    explanation = manager_change_interpretation(
        everyone, same, 2, 3, {False: True, True: True})
    assert "wave 2" in explanation and "wave 3" in explanation
    assert "Statistically uncertain" in explanation
    assert "does not mean nothing happened" in explanation


def test_manager_overview_wave_overlap_and_chart_labels():
    import pandas as pd
    from src.manager_views import _manager_trend_chart, _previous_wave_respondents

    rows = []
    for wave, people in ((1, ("E0", "E1", "E2", "E3", "E4")),
                         (2, ("E0", "E1", "E5", "E6", "E7"))):
        rows.extend({"employee_id": employee, "team_id": "T0", "wave": wave,
                     "responded": 1, **{f"Q{q:02d}": 3 for q in range(1, 13)}}
                    for employee in people)
    df = pd.DataFrame(rows)
    assert _previous_wave_respondents(df) == (2, 3, "wave 1")
    assert _previous_wave_respondents(df.loc[df.wave.eq(1)]) is None
    df.loc[(df.wave.eq(2)) & (df.employee_id.eq("E7")), "responded"] = 0
    assert _previous_wave_respondents(df) == (2, 2, "wave 1")

    trend = pd.DataFrame({"period": [1, 2], "mean": [3.2, 3.4],
                          "pct_engaged": [40.0, 50.0], "employees": [5, 5]})
    spec = _manager_trend_chart(trend, "wave").to_dict()
    assert len(spec["layer"]) == 4
    assert spec["layer"][0]["mark"]["type"] == "area"
    assert spec["layer"][-1]["encoding"]["text"]["field"] == "score_label"
    assert spec["layer"][0]["encoding"]["y"]["axis"] is None


def test_manager_overview_focus_matches_act():
    at = AppTest.from_function(manager_page, args=("Overview", 8, "T0"), default_timeout=30).run()
    assert not at.exception
    from src.manager_views import manager_coaching_brief
    brief = manager_coaching_brief(at.session_state["uploaded_data"], "T0")
    focus = brief["focus"]
    assert any(f"{focus['label']} ({focus['item']})" in element.value
               for element in at.markdown)
    assert any("Compared with wave 2" in element.value for element in at.markdown)
    assert any("See Act" in element.value and "Predictions" in element.value
               for element in at.markdown)


def test_manager_focus_uses_lowest_latest_item_and_coach_practice():
    import pandas as pd
    from src.manager_views import manager_coaching_brief
    from src.tools.insights import ACTION_LIBRARY, brief_markdown, manager_brief

    rows = []
    for wave in (1, 2):
        for i in range(8):
            rows.append({"employee_id": f"E{i}", "team_id": "T0", "wave": wave,
                         "responded": 1,
                         **{f"Q{q:02d}": (2 if q == 7 and wave == 2 else 4)
                            for q in range(1, 13)}})
    df = pd.DataFrame(rows)
    assert manager_brief(df, "T0")["focus"]["item"] != "Q07"
    brief = manager_coaching_brief(df, "T0")
    assert brief["focus"]["item"] == "Q07"
    assert brief["focus"]["team"] == 2
    assert brief["actions"] == ACTION_LIBRARY["Q07"]["actions"]
    assert "lowest reportable Q12 average" in brief_markdown(brief)
    assert "vs company" not in brief_markdown(brief).split("**This month's focus:")[1].split("**Three actions")[0]
    # The same Manager-only brief feeds Act and its generated Coach note.
    at = AppTest.from_function(manager_page, args=("Act", 8, "T0"), default_timeout=30).run()
    assert not at.exception
    assert any("What changed" in e.value for e in at.subheader)


def test_manager_largest_decline_uses_predictions_everyone_result():
    import pandas as pd
    from src.manager_views import manager_largest_decline, manager_change_table

    rows = []
    for wave in (1, 2):
        for i in range(8):
            rows.append({"employee_id": f"E{i}", "team_id": "T0", "wave": wave,
                         "responded": 1,
                         **{f"Q{q:02d}": ((4 + i % 2) if wave == 1 else (1 + i % 2))
                            if q == 7 else 3 + i % 2 for q in range(1, 13)}})
    df = pd.DataFrame(rows)
    detail = manager_change_table(df, 1, 2, same_employees=False)
    row = detail.loc[detail["Question"].str.startswith("Q07")].iloc[0]
    text = manager_largest_decline(df)
    assert row["Status"] == "Passed: fell"
    assert "Q07" in text and "3.00 points" in text
    assert "passed the statistical check" in text
    assert "Everyone who answered" in text and "Same people" in text
    assert "At least two survey waves" in manager_largest_decline(df[df.wave.eq(1)])
    unchanged = df.copy()
    unchanged.loc[unchanged.wave.eq(2), "Q07"] = unchanged.loc[unchanged.wave.eq(1), "Q07"].tolist()
    assert "No reportable Q12 average declined" in manager_largest_decline(unchanged)


def test_manager_decline_uncertain_and_unavailable_are_not_overstated():
    import pandas as pd
    from src.manager_views import manager_largest_decline

    rows = []
    for wave in (1, 2):
        for i in range(8):
            rows.append({"employee_id": f"E{i}", "team_id": "T0", "wave": wave,
                         "responded": 1,
                         **{f"Q{q:02d}": (2 + i % 3) if q != 7 else
                            (2 + i % 3 if wave == 1 else 1 + i % 3)
                            for q in range(1, 13)}})
    df = pd.DataFrame(rows)
    answer = manager_largest_decline(df)
    assert "Largest observed decline" in answer
    assert "statistically uncertain" in answer
    suppressed = df.copy()
    suppressed.loc[(suppressed.wave.eq(2)) & (suppressed.employee_id.isin([f"E{i}" for i in range(4)])),
                   "responded"] = 0
    assert "do not have enough reportable" in manager_largest_decline(suppressed)


def _trust_frame(waves=(1, 2, 3), teams=("T0",), outcomes=False):
    import pandas as pd
    rows = []
    for wave in waves:
        for team in teams:
            for person in range(8):
                row = {"employee_id": f"{team}-E{person}", "team_id": team,
                       "manager_id": "M000004", "wave": wave, "responded": 1,
                       **{f"Q{q:02d}": 2 + (person + q + wave) % 4 for q in range(1, 13)}}
                if outcomes:
                    row["left_voluntarily_12m"] = float(person == 0) if wave == waves[0] else float("nan")
                rows.append(row)
    return pd.DataFrame(rows)


def test_manager_trust_survey_only_and_forecast_states():
    from src.manager_views import manager_trust_summary
    from src.tools.prediction import forecast_engagement

    single = _trust_frame(waves=(1,))
    one = manager_trust_summary(single, {})
    assert one["Current survey"][0] == "Available"
    assert one["Changes across waves"][0] == "Unavailable"
    assert one["Outcome context for coaching"][0] == "Unavailable"
    assert one["Next-survey forecast"][0] == "Unavailable"
    multi = _trust_frame(teams=("T0", "T1"))
    status = manager_trust_summary(multi, {})
    assert status["Changes across waves"][0] == "Available"
    assert (status["Next-survey forecast"][0] == "Available") == forecast_engagement(multi)["available"]


def test_manager_trust_keeps_survey_and_model_waves_separate():
    from src.manager_views import manager_trust_summary

    frame = _trust_frame(waves=(1, 2, 3, 4), outcomes=True)
    status = manager_trust_summary(frame, {})
    assert "wave 4" in status["Current survey"][1]
    assert "wave 1" in status["Outcome context for coaching"][1]
    assert status["Outcome context for coaching"][0] == "Available"


def test_manager_trust_supported_caution_and_older_check_wave():
    from src.manager_views import manager_trust_summary

    frame = _trust_frame(waves=(1, 2, 3))
    warning = {"code": "NR_DATA", "status": "WARN", "check": "Nonrespondents",
               "detail": "Only completed surveys"}
    latest = manager_trust_summary(frame, {"summary": {"base_wave": 3},
                                           "checks": [warning]})
    assert latest["Current survey"][0] == "Use with care"
    assert "Nonresponse bias" in latest["Current survey"][1]
    older = manager_trust_summary(frame, {"summary": {"base_wave": 1},
                                          "checks": [warning]})
    assert older["Current survey"][0] == "Available"


def test_manager_trust_blocked_multiteam_scope_is_fixed_and_private():
    at = AppTest.from_function(manager_page, args=("Trust", 4, "All my teams", True),
                               default_timeout=30).run()
    assert not at.exception
    assert len(at.info) == 1 and "reporting minimum" in at.info[0].value
    assert not at.metric and not at.expander and not at.dataframe
    assert not any("T0" in value or "T1" in value for value in
                   [item.value for item in at.info])


def test_manager_trust_health_block_does_not_show_check_detail():
    report = {"summary": {"blocked_outcomes": ["all"]},
              "checks": [{"code": "INT_DUPLICATE", "status": "FAIL",
                          "check": "Duplicate employee", "detail": "PRIVATE_SMALL_CELL"}]}
    at = AppTest.from_function(manager_page, args=("Trust", 8, "T0", False, report),
                               default_timeout=30).run()
    assert not at.exception
    assert len(at.info) == 1 and "reporting minimum" in at.info[0].value
    assert "PRIVATE_SMALL_CELL" not in " ".join(
        item.value for item in [*at.info, *at.markdown, *at.error])
    assert not at.metric and not at.expander


def test_manager_trust_technical_details_exclude_subgroup_values():
    report = {"summary": {"checks_run": 2, "pass": 0, "warn": 2, "fail": 0,
                          "base_wave": 3, "blocked_outcomes": []},
              "checks": [
                  {"code": "NR_DATA", "status": "WARN", "check": "Nonrespondents",
                   "detail": "Only completed surveys"},
                  {"code": "NR_GAP_department", "status": "WARN",
                   "check": "Response gap by department",
                   "detail": "PRIVATE_SUBGROUP has fewer than five people"}]}
    at = AppTest.from_function(manager_page, args=("Trust", 8, "T0", False, report),
                               default_timeout=30).run()
    assert not at.exception
    assert [metric.value for metric in at.metric] == ["2", "0", "2", "0"]
    rendered = " ".join(item.value for item in [*at.markdown, *at.info])
    assert "Only completed surveys" in rendered
    assert "Nonresponse bias could not be checked" in rendered
    assert "Passed means a specific check found no issue" in rendered
    assert any("Some check details are omitted" in item.value for item in at.caption)
    assert "PRIVATE_SUBGROUP" not in rendered
    assert any(exp.label == "Technical details" for exp in at.expander)
