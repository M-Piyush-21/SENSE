"""Automated Streamlit AppTest covering all 8 pages of streamlit_app.py."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

STREAMLIT_APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"

PAGES = [
    "Overview",
    "Live Prediction",
    "Sensor Analytics",
    "Model Intelligence",
    "Agent Lab",
    "Energy Intelligence",
    "Privacy & Ethics",
    "Project Information",
]


def test_streamlit_all_pages_render_without_error() -> None:
    at = AppTest.from_file(STREAMLIT_APP, default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on Streamlit page '{page_name}': {at.exception}"
