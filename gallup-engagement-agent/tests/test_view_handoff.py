"""A view link supplies a referent, never evidence or permissions."""

from pathlib import Path

import pandas as pd

from src.auth import HR, MANAGER
from src.tools.analyst_catalog import AnalystContext, execute
from src.tools.financial import Assumptions
from src.tools.insights import analysis_frame
from src.tools.view_handoff import VIEW_STATE_KEY, accept_view_link, current_view_handoff
from src.tools.waves import model_wave


UPLOAD = (Path(__file__).resolve().parents[2] / "synthetic_data_v2" /
          "six_wave_demo" / "uploads" / "long_main_seed01_wave_01_asof.csv")


def state():
    frame = pd.read_csv(UPLOAD)
    return {"authenticated": True, "user_id": "hr", "role": HR,
            "upload_signature": "content-a", "upload_identity": "content-a",
            "scope_signature": "content-a:hr", "uploaded_data": frame}


def test_heatmap_link_rebuilds_current_descriptive_result_without_carrying_values():
    session = state()
    wave = str(model_wave(session["uploaded_data"]))
    assert accept_view_link(session, "team_drilldown.heatmap", "content-a", wave)
    handoff = current_view_handoff(session)
    assert handoff["rule_id"] == "rank_teams.heatmap"
    assert "rows" not in handoff and "values" not in handoff
    frame = session["uploaded_data"]
    ctx = AnalystContext(frame, None, None,
                         Assumptions(headcount=len(analysis_frame(frame))),
                         "hr", HR, "content-a", session["scope_signature"])
    result = execute(ctx, handoff["operation"], handoff["arguments"])
    assert result["rule_id"] == handoff["rule_id"]
    assert result["ranking_basis"] == "q12_descriptive"


def test_view_link_rejects_changed_upload_role_scope_and_wave():
    session = state()
    wave = str(model_wave(session["uploaded_data"]))
    assert not accept_view_link(session, "team_drilldown.heatmap", "other", wave)
    assert not accept_view_link(session, "team_drilldown.heatmap", "content-a", "other-wave")
    assert accept_view_link(session, "team_drilldown.heatmap", "content-a", wave)
    session["scope_signature"] = "different-scope"
    assert current_view_handoff(session) is None
    assert VIEW_STATE_KEY not in session
    session["scope_signature"] = "content-a:hr"
    assert accept_view_link(session, "team_drilldown.heatmap", "content-a", wave)
    session["role"] = MANAGER
    assert current_view_handoff(session) is None
    session["role"] = HR
    assert accept_view_link(session, "team_drilldown.heatmap", "content-a", wave)
    session["upload_identity"] = "different-content-same-name"
    assert current_view_handoff(session) is None
