"""Focused renders through the registered composed navigation paths."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.auth import CEO_CFO
from src.tools.data_ingestion import validate_uploaded_data


ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT.parent / "synthetic_data_v2" / "six_wave_demo" / "uploads"


@pytest.mark.parametrize("upload", ["long_main_seed01_wave_01_asof.csv",
                                    "long_main_seed01_wave_05_asof.csv"])
def test_shared_result_pages_render_from_uploaded_data(upload):
    path = UPLOADS / upload
    import pandas as pd
    data = pd.read_csv(path)
    validation = validate_uploaded_data(data)
    for page in ("overview.py", "action_story.py", "teams.py", "financials.py",
                 "predictions.py", "agent.py"):
        app = AppTest.from_file(str(ROOT / "app_pages" / page), default_timeout=120)
        app.session_state["uploaded_data"] = data
        app.session_state["uploaded_validation"] = validation
        app.session_state["authenticated"] = True
        app.session_state["role"] = CEO_CFO
        app.session_state["user_id"] = "executive"
        app.session_state["upload_signature"] = upload
        app.session_state["upload_identity"] = upload
        app.session_state["scope_signature"] = upload + ":company"
        app.run()
        assert not app.exception, (page, [error.value for error in app.exception])
