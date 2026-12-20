"""Сквозная проверка GUI без браузера (встроенное средство тестирования Streamlit)."""
import os

import pytest
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import data_snapshots
from gui_pages import PAGES

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(data_snapshots, "SNAP_DIR", str(tmp_path))
    monkeypatch.setattr(data_snapshots, "INDEX_FILE", str(tmp_path / "ingestion_log.csv"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    [b for b in at.sidebar.button if "Запустить" in b.label][0].click().run()
    return at


def test_start_screen_has_hint():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception and at.info


def test_all_pages_open_without_errors(app):
    assert not app.exception
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        assert not app.error, page


def test_filters_change_metrics(app):
    full = {m.label: m.value for m in app.metric}
    flt = {w.label: w for w in app.sidebar.multiselect}["Корпус"]
    flt.set_value(["Anderson Hall"]).run()
    assert {m.label: m.value for m in app.metric} != full
