"""대시보드가 예외 없이 4개 화면을 모두 그리는지 (대회 CSV가 없으면 합성 데이터로 실행)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")


def test_dashboard_runs():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 2
