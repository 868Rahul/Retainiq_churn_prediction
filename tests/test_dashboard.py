"""Optional local release verification. Synthetic CI does not require a model."""

from pathlib import Path
import pytest


@pytest.mark.skipif(not Path("runtime/active.json").exists(), reason="No demo release")
def test_dashboard(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from sqlalchemy import create_engine
    from retainiq import database

    monkeypatch.setattr(database, "engine", create_engine("sqlite:///" + str(tmp_path / "ui.db")))

    screen = AppTest.from_file("dashboard/app.py", default_timeout=120).run()
    assert not screen.exception
    for title in screen.radio[0].options:
        screen.radio[0].set_value(title).run()
        assert not screen.exception and not screen.error, title
        if title == "Customer prediction":
            screen.button[0].click().run()
            assert not screen.exception and not screen.error
            assert screen.metric[0].label == "Churn probability"
