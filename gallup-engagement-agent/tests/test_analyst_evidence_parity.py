"""Focused, offline checks for discoverable and bounded Ask AI evidence."""

from dataclasses import replace
import json
from pathlib import Path

import pandas as pd
import pytest

from src.auth import CEO_CFO, HR, MANAGER
from src.tools.analyst_catalog import (
    AnalystContext, EvidenceUnavailable, available_catalog, execute,
)
from src.tools.analyst_runtime import _issue_code, _issue_message
from src.tools.financial import Assumptions
from src.tools.insights import analysis_frame


UPLOADS = Path(__file__).resolve().parents[2] / "synthetic_data_v2" / "six_wave_demo" / "uploads"


def context(frame, *, role=HR):
    manager_id = "M001" if role == MANAGER else None
    return AnalystContext(
        frame, None, None, Assumptions(headcount=len(analysis_frame(frame))),
        role.lower(), role, "upload-content-a", "authorized-scope-a", manager_id,
    )


@pytest.mark.parametrize("role", [HR, CEO_CFO])
def test_full_access_roles_discover_page_results_without_raw_records(role):
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    catalog = available_catalog(context(frame, role=role))
    shown = {(view["page"], view["result"]) for view in catalog["page_results"]}
    assert ("Team drill-down", "Q12 heatmap") in shown
    assert ("Financial Impact", "Department costs") in shown
    assert ("Trust", "Calculation methods") in shown
    assert "employee_id" not in json.dumps(catalog)


@pytest.mark.parametrize("upload", ["long_main_seed01_wave_01_asof.csv",
                                    "long_main_seed01_wave_05_asof.csv"])
def test_heatmap_pages_preserve_display_order_and_result_metadata(upload):
    frame = pd.read_csv(UPLOADS / upload)
    ctx = context(frame)
    first = execute(ctx, "rank_teams", {"basis": "heatmap", "limit": 25})
    next_offset = first["pagination"]["next_offset"]
    assert first["rows"] and next_offset == len(first["rows"])
    assert first["pagination"]["total_rows"] >= 25
    assert len(json.dumps(first)) <= 9100  # result_id is appended after the payload cap
    assert first["rule_id"] == "rank_teams.heatmap"
    assert first["wave"] is not None
    assert first["availability"] in {"available", "partial"}
    assert "employee_id" not in json.dumps(first)
    second = execute(ctx, "rank_teams", {"basis": "heatmap", "limit": 25,
                                         "offset": next_offset})
    assert second["rows"]
    assert second["pagination"]["offset"] == next_offset
    assert second["rows"][0]["team_id"] != first["rows"][-1]["team_id"]
    assert second["result_id"] != first["result_id"]


def test_manager_all_team_waves_require_each_team_cell_to_be_reportable():
    rows = []
    for wave in (1, 2):
        for team in ("T001", "T002"):
            size = 4 if (wave, team) == (1, "T002") else 6
            for person in range(size):
                row = {"wave": wave, "team_id": team, "manager_id": "M001",
                       "employee_id": f"{team}-{person}"}
                row.update({f"Q{item:02d}": 3.0 if team == "T001" else 5.0
                            for item in range(1, 13)})
                rows.append(row)
    ctx = context(pd.DataFrame(rows), role=MANAGER)
    catalog = available_catalog(ctx)
    assert "financial_receipt" not in catalog["operations"]
    assert "rank_teams" not in catalog["operations"]
    assert any(view["result"] == "Survey history" for view in catalog["page_results"])
    assert any(view["operation"] == "q12_items" and
               view["arguments"]["scope"] == "authorized_teams"
               for view in catalog["page_results"])
    with pytest.raises(EvidenceUnavailable):
        execute(ctx, "metrics", {"scope": "company", "measure": "q12_average"})
    history = execute(ctx, "series", {"measure": "q12_average", "group_by": "wave"})
    by_wave = {row["wave"]: row for row in history["rows"]}
    assert by_wave[1]["respondents"] == 6
    assert by_wave[1]["value"] == 3.0
    assert by_wave[2]["respondents"] == 12
    assert by_wave[2]["value"] == 4.0
    assert history["values"]["scope"] == "all_my_teams"
    item_means = execute(ctx, "q12_items", {"scope": "authorized_teams", "wave": 1})
    assert item_means["rows"][0]["respondents"] == 6
    assert "company_score" not in item_means["rows"][0]
    teams = execute(ctx, "series", {"measure": "q12_average", "group_by": "team", "wave": 1})
    assert [row["team"] for row in teams["rows"]] == ["T001"]
    with pytest.raises(EvidenceUnavailable):
        execute(ctx, "metrics", {"scope": "team", "id": "T002",
                                 "measure": "q12_average", "wave": 1})


def test_manager_all_team_outcomes_exclude_a_partially_observed_team_wave():
    rows = []
    for team in ("T001", "T002"):
        for person in range(6):
            row = {"wave": 1, "team_id": team, "manager_id": "M001",
                   "employee_id": f"{team}-{person}",
                   "unplanned_absence_days_6m": (1 if team == "T001" else
                                                 5 if person < 4 else None)}
            row.update({f"Q{item:02d}": 3.0 for item in range(1, 13)})
            rows.append(row)
    frame = pd.DataFrame(rows)
    ctx = context(frame, role=MANAGER)
    result = execute(ctx, "metrics", {"scope": "authorized_teams", "wave": 1,
                                      "measure": "unplanned_absence"})
    assert result["respondents"] == 6
    assert result["values"]["value"] == 1
    with pytest.raises(EvidenceUnavailable, match="observed outcomes"):
        execute(ctx, "metrics", {"scope": "team", "id": "T002", "wave": 1,
                                 "measure": "unplanned_absence"})


def test_result_boundary_rejects_accidental_individual_record():
    frame = pd.read_csv(UPLOADS / "long_main_seed01_wave_01_asof.csv")
    report = {"summary": {"employee_id": "E123", "blocked_outcomes": []},
              "checks": []}
    ctx = replace(context(frame), health_report=report)
    with pytest.raises(EvidenceUnavailable, match="Individual records"):
        execute(ctx, "data_health", {})
    with pytest.raises(EvidenceUnavailable, match="Individual records"):
        execute(context(frame), "metrics", {"employee_id": "E123"})


def test_unpageable_size_limit_has_a_specific_next_step():
    failure = EvidenceUnavailable("This result needs a narrower scope or fewer fields.")
    assert _issue_code(failure) == "result_limit"
    assert "narrower scope" in _issue_message("result_limit")
