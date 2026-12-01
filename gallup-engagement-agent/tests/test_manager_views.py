from streamlit.testing.v1 import AppTest


def manager_page(title, count=8, selected="All my teams", multiple=False):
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
    render({"title": title, "icon": ":material/groups:"})


def test_manager_pages_render_aggregates_only():
    for title in ("Overview", "Act", "Predictions & Risk", "Trust", "Tools"):
        at = AppTest.from_function(manager_page, args=(title,), default_timeout=30).run()
        assert not at.exception, [e.value for e in at.exception]
        if title == "Predictions & Risk":
            assert len(at.dataframe) == 1
        else:
            assert not at.dataframe
        assert not at.get("download_button")
        assert not at.chat_input
        assert not at.segmented_control
        assert not any("unavailable for the selected" in e.value for e in at.info)
        if title == "Overview":
            assert len(at.metric) == 1
            assert at.metric[0].label == "Employees classified as engaged"
            assert at.metric[0].value.endswith("%")
        if title == "Act":
            assert any(b.label == "Generate Manager Coaching Note" for b in at.button)


def test_single_team_coach_and_privacy():
    at = AppTest.from_function(manager_page, args=("Act", 8, "T0"), default_timeout=30).run()
    assert not at.exception
    assert any(b.label == "Generate Manager Coaching Note" for b in at.button)
    assert not any("company" in m.value.lower() for m in at.markdown)
    for title in ("Overview", "Act", "Predictions & Risk", "Trust", "Tools"):
        at = AppTest.from_function(manager_page, args=(title, 4, "T0"), default_timeout=30).run()
        assert not at.exception
        assert any("minimum of 5" in e.value for e in at.info)
        assert not at.button


def test_multi_team_views_and_context_reset():
    for title in ("Overview", "Act", "Predictions & Risk", "Trust", "Tools"):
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
    assert any("Showing the verified brief" in c.value for c in at.caption)
    at.button(key="manager_coach_toggle").click().run()
    assert not at.session_state["manager_coach_expanded"]
    assert not any("Showing the verified brief" in c.value for c in at.caption)
    at.button(key="manager_coach_toggle").click().run()
    assert at.session_state["manager_coach_expanded"]
    assert any("Showing the verified brief" in c.value for c in at.caption)
    assert not at.exception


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
