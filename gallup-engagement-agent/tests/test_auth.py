"""Focused tests for prototype identity and manager scope."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.auth import ALL_MY_TEAMS, MANAGER, authenticate, authorized_teams, scoped_frame
from src.agent import PROJECT_ROOT
from src.hub import build_pages
from src.layout import MANAGER_NAVIGATION, NAVIGATION


def test_accounts_and_invalid_password():
    assert authenticate("executive", "EngagAI-Exec-2026")["role"] == "CEO_CFO"
    assert authenticate("hr", "EngagAI-HR-2026")["role"] == "HR"
    for manager in ("M000004", "M000013", "M000015"):
        assert authenticate(manager, f"EngagAI-{manager}") == {
            "user_id": manager, "role": MANAGER, "manager_id": manager}
    assert authenticate("executive", "wrong") is None
    assert authenticate("unknown", "anything") is None


def test_multiple_current_teams_include_complete_history():
    frame = pd.DataFrame({
        "wave": [1, 1, 1, 2, 2, 2],
        "manager_id": ["M000004", "M000099", "M000099", " M000004 ", "m000004", "M000001"],
        "team_id": ["OLD", "T1", "T2", "T1", "T2", "OTHER"],
    })
    teams = authorized_teams(frame, "m000004")
    assert teams == ("T1", "T2")
    scoped = scoped_frame(frame, "M000004", teams, ALL_MY_TEAMS)
    assert set(scoped.team_id) == {"T1", "T2"}
    assert scoped.wave.tolist() == [1, 1, 2, 2]
    assert set(scoped_frame(frame, "M000004", teams, "T2").team_id) == {"T2"}
    assert scoped_frame(frame, "M000004", teams, "OTHER").empty
    assert scoped_frame(frame, "M000004", ("OTHER",), ALL_MY_TEAMS).empty
    assert authorized_teams(frame, "MISSING") == ()
    assert authorized_teams(frame.drop(columns="manager_id"), "M000004") == ()


def test_historical_manager_has_no_current_access():
    frame = pd.DataFrame({"wave": [1, 2, 3], "manager_id": [" M000000 ", "M000000", "M000009"],
                          "team_id": ["T0", "T0", "T0"]})
    teams = authorized_teams(frame, "m000000")
    assert teams == ()
    scoped = scoped_frame(frame, "M000000", teams, ALL_MY_TEAMS)
    assert scoped.empty
    assert scoped_frame(frame, "M000009", authorized_teams(frame, "M000009"),
                        ALL_MY_TEAMS).wave.tolist() == [1, 2, 3]


def test_current_five_year_demo_manager_assignments():
    path = PROJECT_ROOT.parent / "synthetic_data_v2" / "gallup_5yr_demo_upload.csv"
    frame = pd.read_csv(path, usecols=["wave", "manager_id", "team_id", "department"])
    expected = {
        "M000004": ("T000004", "Sales"),
        "M000013": ("T000013", "Customer Service"),
        "M000015": ("T000015", "Finance"),
    }
    for manager, (team, department) in expected.items():
        teams = authorized_teams(frame, manager)
        assert teams == (team,)
        scoped = scoped_frame(frame, manager, teams, ALL_MY_TEAMS)
        assert set(scoped.wave) == {1, 2, 3, 4, 5}
        assert set(scoped.team_id) == {team}
        assert set(scoped.department) == {department}
    assert frame.manager_id.eq("M000000").any()
    assert authorized_teams(frame, "M000000") == ()
    assert scoped_frame(frame, "M000000", (), ALL_MY_TEAMS).empty


def test_login_gate_and_executive_navigation():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert len(at.file_uploader) == 0
    assert [page["page_name"] for page in at._registered_pages.values()] == ["Sign in"]
    at.text_input[0].set_value("executive")
    at.text_input[1].set_value("EngagAI-Exec-2026")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["role"] == "CEO_CFO"
    assert len(at.file_uploader) == 1
    assert {page["page_name"] for page in at._registered_pages.values()} >= {
        "Overview", "Strategy: act", "Financial impact", "Team drill-down", "Trust", "Tools"}


def test_executive_and_hr_share_sidebar_labels_without_changing_manager_navigation():
    expected_sections = ["Organization", "Teams", "Evidence & tools"]
    expected_titles = [
        "Overview", "Strategy: act", "Financial impact", "Predictions & risk",
        "Team drill-down", "Trust", "Tools",
    ]
    for role in ("CEO_CFO", "HR"):
        pages, _ = build_pages(role)
        assert list(pages) == expected_sections
        assert len([page for section in pages.values() for page in section]) == len(expected_titles)
    assert [entry.get("nav_label", entry["title"])
            for entries in NAVIGATION.values() for entry in entries] == expected_titles
    assert [entry["title"] for entries in MANAGER_NAVIGATION.values()
            for entry in entries] == ["Overview", "Act", "Predictions", "Trust", "Tools"]
    assert NAVIGATION["Organization"][0]["title"] == "Executive summary"
    assert NAVIGATION["Organization"][1]["title"] == "Strategy: where to act"


def test_hr_login_and_upload():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45).run()
    at.text_input[0].set_value("hr")
    at.text_input[1].set_value("EngagAI-HR-2026")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["role"] == "HR"
    assert {page["page_name"] for page in at._registered_pages.values()} == {
        "Overview", "Strategy: act", "Financial impact", "Predictions & risk",
        "Team drill-down", "Trust", "Tools"}
    at.file_uploader(key="data_file").upload("teams.csv", _survey(), "text/csv").run()
    assert not at.exception
    assert set(at.session_state["uploaded_data"].team_id) == {"T0", "T1"}


def _survey(managers=("M000004", "M000013")):
    rows = []
    for index, manager in enumerate(managers):
        for employee in range(6):
            rows.append({"employee_id": f"E{index}-{employee}", "manager_id": manager,
                         "team_id": f"T{index}", "department": f"D{index}",
                         **{f"Q{item:02d}": 4 for item in range(1, 13)}})
    return pd.DataFrame(rows).to_csv(index=False).encode()


def _login_manager(manager):
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45).run()
    at.text_input[0].set_value(manager)
    at.text_input[1].set_value(f"EngagAI-{manager}")
    at.button[0].click().run()
    return at


def test_manager_upload_scope_and_missing_manager():
    at = _login_manager("M000004")
    assert not at.exception
    assert {page["page_name"] for page in at._registered_pages.values()} == {
        "Overview", "Act", "Predictions", "Trust", "Tools"}
    at.file_uploader(key="data_file").upload("teams.csv", _survey(), "text/csv").run()
    assert not at.exception
    assert at.session_state["authorized_team_ids"] == ("T0",)
    assert at.session_state["selected_manager_scope"] == "T0"
    assert set(at.session_state["uploaded_data"].team_id) == {"T0"}
    at.file_uploader(key="data_file").upload("other.csv", _survey(("M000013",)), "text/csv").run()
    assert not at.exception
    assert at.session_state["uploaded_data"] is None
    assert any("No teams are associated" in error.value for error in at.error)


def test_other_manager_accounts_get_distinct_teams():
    for manager, team in (("M000013", "T1"), ("M000015", "T2")):
        at = _login_manager(manager)
        at.file_uploader(key="data_file").upload(
            "teams.csv", _survey(("M000004", "M000013", "M000015")), "text/csv").run()
        assert not at.exception
        assert at.session_state["authorized_team_ids"] == (team,)
        assert set(at.session_state["uploaded_data"].team_id) == {team}


def test_manager_scope_switch_and_logout():
    at = _login_manager("M000004")
    at.file_uploader(key="data_file").upload(
        "two_teams.csv", _survey(("M000004", "M000004")), "text/csv").run()
    assert at.session_state["authorized_team_ids"] == ("T0", "T1")
    assert set(at.session_state["uploaded_data"].team_id) == {"T0", "T1"}
    at.selectbox(key="selected_manager_scope").set_value("T1").run()
    assert not at.exception
    assert set(at.session_state["uploaded_data"].team_id) == {"T1"}
    at.button[0].click().run()
    assert not at.exception
    assert len(at.file_uploader) == 0
    assert [page["page_name"] for page in at._registered_pages.values()] == ["Sign in"]
    assert "manager_id" not in at.session_state
    assert "uploaded_data" not in at.session_state
