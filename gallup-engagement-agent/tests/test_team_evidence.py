"""Selected HR Team drill-down evidence, without Streamlit or provider calls."""

import numpy as np
import pandas as pd

from src.tools.dashboard import team_watchlist
from src.tools.insights import team_scorecard
from src.tools.team_evidence import selected_team_evidence
from tests.test_insights import _priority_fixture


def _evidence(data, team_id, risk_results=None):
    scorecard = team_scorecard(data)
    watchlist = team_watchlist(scorecard, risk_results)
    row = watchlist.set_index("team_id").loc[team_id].copy()
    row["team_id"] = team_id
    return selected_team_evidence(data, scorecard, row, risk_results), row


def test_qualifying_priority_has_separate_observed_comparison():
    evidence, row = _evidence(_priority_fixture(12, 2), "T000")
    assert row["priority"] and row["needs_attention"]
    assert "Priority: Yes" in evidence["priority_text"]
    assert "Meets the focus condition" in evidence["focus_line"]
    assert any("Voluntary turnover" in line and "worse than company" in line
               for line in evidence["outcomes"])
    assert "because of Priority" in evidence["risk_text"]


def test_qualifying_team_outside_cap_is_distinguished():
    data = _priority_fixture(40, 10)
    scorecard = team_scorecard(data)
    outside = scorecard.loc[scorecard["meets_priority_rules"] & ~scorecard["priority"]].iloc[0]
    evidence, row = _evidence(data, outside["team_id"])
    assert not row["priority"]
    assert "outside the selection cap" in evidence["priority_text"]


def test_useful_risk_band_explains_attention_without_priority():
    data = _priority_fixture(12, 2).assign(unplanned_absence_days_6m=0)
    risks = {"turnover": {"status": "useful", "show_percentages": False, "teams": pd.DataFrame(
        [{"team_id": "T002", "risk_band": "High"}])}}
    evidence, row = _evidence(data, "T002", risks)
    assert not row["priority"] and row["needs_attention"]
    assert "Priority: No" in evidence["priority_text"]
    assert "high turnover risk" in evidence["risk_text"]


def test_neither_flag_does_not_imply_low_risk():
    evidence, row = _evidence(
        _priority_fixture(12, 2).assign(unplanned_absence_days_6m=0), "T003")
    assert not row["priority"] and not row["needs_attention"]
    assert "Priority: No" in evidence["priority_text"]
    assert "does not meet both" in evidence["priority_text"]
    assert "not a low-risk finding" in evidence["risk_text"]


def test_missing_outcomes_are_named_without_false_priority():
    evidence, row = _evidence(_priority_fixture(12, 0, outcomes=False), "T000")
    assert not row["priority"] and not row["needs_attention"]
    assert "cannot be assessed" in evidence["priority_text"]
    assert "does not meet" not in evidence["priority_text"]
    assert any("turnover comparison" in item for item in evidence["unavailable"])
    assert any("absence comparison" in item for item in evidence["unavailable"])


def test_missing_focus_comparison_does_not_claim_rule_failure():
    data = _priority_fixture(12, 2).assign(unplanned_absence_days_6m=0)
    scorecard = team_scorecard(data)
    scorecard.loc[scorecard["team_id"].eq("T003"), "company_focus_score"] = np.nan
    row = team_watchlist(scorecard, {}).set_index("team_id").loc["T003"].copy()
    row["team_id"] = "T003"
    evidence = selected_team_evidence(data, scorecard, row, {})
    assert "cannot be assessed" in evidence["priority_text"]
    assert evidence["focus_line"] == "Focus comparison unavailable."
    assert "focus comparison" in evidence["unavailable"]


def test_nonfinite_outcome_and_baseline_are_unavailable():
    data = _priority_fixture(12, 2)
    for field in ("turnover", "company_turnover"):
        for value in (np.inf, -np.inf, np.nan):
            scorecard = team_scorecard(data)
            scorecard.loc[scorecard["team_id"].eq("T003"), field] = value
            row = team_watchlist(scorecard, {}).set_index("team_id").loc["T003"].copy()
            row["team_id"] = "T003"
            evidence = selected_team_evidence(data, scorecard, row, {})
            assert "cannot be assessed" in evidence["priority_text"]
            assert not evidence["outcomes"]
            assert any("turnover comparison" in item for item in evidence["unavailable"])
            assert "inf" not in str(evidence).lower()
            assert "nan" not in str(evidence).lower()


def test_small_team_is_suppressed_before_any_detail():
    data = pd.concat([_priority_fixture(12, 0, outcomes=False),
                      _priority_fixture(1, 0, outcomes=False).assign(team_id="SMALL").head(4)],
                     ignore_index=True)
    scorecard = team_scorecard(data)
    row = pd.Series({"team_id": "SMALL", "priority": False, "needs_attention": False})
    evidence = selected_team_evidence(data, scorecard, row, {})
    assert not evidence["reportable"]
    assert "focus_line" not in evidence


def test_different_risk_and_priority_waves_are_labeled_separately():
    first = _priority_fixture(12, 2)
    second = first.copy().assign(wave=2, left_voluntarily_12m=float("nan"))
    data = pd.concat([first, second], ignore_index=True)
    risks = {"turnover": {"status": "useful", "show_percentages": False, "teams": pd.DataFrame(
        [{"team_id": "T002", "risk_band": "Elevated"}])}}
    evidence, _ = _evidence(data, "T002", risks)
    assert evidence["priority_wave"] == "wave 1"
    assert evidence["risk_wave"] == "wave 2"


def test_conflicting_display_flag_is_not_explained():
    data = _priority_fixture(12, 0, outcomes=False)
    scorecard = team_scorecard(data)
    row = team_watchlist(scorecard, {}).iloc[0].copy()
    row["priority"] = True
    evidence = selected_team_evidence(data, scorecard, row, {})
    assert not evidence["consistent"]
    assert "priority_text" not in evidence
