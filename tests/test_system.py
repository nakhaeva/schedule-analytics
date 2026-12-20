"""Автоматические тесты системы. Запуск: pytest -q"""
import pandas as pd
import pytest

import data_snapshots
from data_analysis import find_overlaps
from data_events import load_events, find_event_conflicts
from data_forecast import forecast_next, next_semester, sort_semesters
from data_processing import prepare_data
from eval_data import Schedule
from evaluate import accuracy, check_recommendations, full_conflicts

COLS = ["session_id", "semester", "day", "course_code", "section", "teacher", "room_id",
        "start_min", "end_min"]


def table(rows):
    return pd.DataFrame(rows, columns=COLS)


@pytest.fixture(scope="module")
def acc():
    return accuracy(seed=11)


# ---- правила выявления пересечений -------------------------------------
def test_overlap_detected():
    df = table([(1, "S", "Mon", "A", 1, "T1", "R1", 480, 570), (2, "S", "Mon", "B", 1, "T1", "R2", 540, 630)])
    assert len(find_overlaps(df, "teacher", "x")) == 1


def test_adjacent_intervals_are_not_conflict():
    df = table([(1, "S", "Mon", "A", 1, "T1", "R1", 480, 570), (2, "S", "Mon", "B", 1, "T1", "R1", 570, 660)])
    assert find_overlaps(df, "teacher", "x").empty


def test_other_day_or_semester_is_not_conflict():
    df = table([(1, "S1", "Mon", "A", 1, "T1", "R1", 480, 570), (2, "S2", "Mon", "B", 1, "T1", "R1", 480, 570),
                (3, "S1", "Tue", "C", 1, "T1", "R1", 480, 570)])
    assert find_overlaps(df, "teacher", "x").empty


def test_stream_lecture_is_allowed_match():
    df = table([(1, "S", "Mon", "A", 1, "T1", "R1", 480, 570), (2, "S", "Mon", "A", 2, "T1", "R1", 480, 570)])
    assert (find_overlaps(df, "room_id", "x")["status"] == "Допустимое совпадение").all()


# ---- тестовый набор с внесёнными пересечениями -------------------------
def test_clean_base_has_no_conflicts():
    sch = Schedule(3)
    sch.make_base(150)
    path = "eval_output/_clean.csv"
    pd.DataFrame(sch.rows).to_csv(path, index=False)
    df, _ = prepare_data(path)
    assert (full_conflicts(df, None)["status"] == "Конфликт").sum() == 0


@pytest.mark.parametrize("typ", ["Конфликт преподавателя", "Конфликт аудитории",
                                 "Превышение вместимости", "Занятие и мероприятие"])
def test_recall_and_precision_are_one(acc, typ):
    row = acc["table"].set_index("Тип").loc[typ]
    assert row["Полнота"] == 1.0 and row["Точность"] == 1.0


def test_no_false_positives_on_traps(acc):
    assert acc["total"]["FP"] == 0 and acc["traps"] > 0


def test_all_stream_lectures_recognized(acc):
    assert acc["streams_ok"] == acc["streams"]


def test_data_quality_report_matches_injected_errors(acc):
    assert acc["dq_ok"]


def test_numeric_room_numbers_do_not_break_loading(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame([{"course_code": "A1", "course_title": "t", "section_number": "001", "meeting_days": "Mon",
                   "start_time": "08:00", "end_time": "09:30", "instructor": "Smith A.", "building_name": "B",
                   "room": 101, "room_capacity": 30, "current_enrollment": 10, "semester": "Fall 2024"}]).to_csv(p, index=False)
    df, _ = prepare_data(str(p))
    assert df.loc[0, "room_id"] == "B 101"


def test_event_room_matches_with_blank_cells(tmp_path):
    p = tmp_path / "e.csv"
    pd.DataFrame([{"event_id": "E1", "title": "x", "type": "t", "day": "Mon", "start_time": "08:00",
                   "end_time": "10:00", "building_name": "B", "room": "101", "cancels_classes": "no"},
                  {"event_id": "E2", "title": "y", "type": "t", "day": "Tue", "start_time": "08:00",
                   "end_time": "10:00", "building_name": "B", "room": None, "cancels_classes": "yes"}]).to_csv(p, index=False)
    assert load_events(str(p)).loc[0, "room_id"] == "B 101"


# ---- рекомендации ---------------------------------------------------------
def test_recommendations_resolve_conflicts(acc):
    res = check_recommendations(acc["df"], acc["events"], acc["conflicts"])
    has = res[res["Есть вариант"]]
    assert has["Устранён"].all() and has["Новых"].sum() == 0


# ---- срезы -----------------------------------------------------------------
def test_snapshot_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(data_snapshots, "SNAP_DIR", str(tmp_path))
    monkeypatch.setattr(data_snapshots, "INDEX_FILE", str(tmp_path / "ingestion_log.csv"))
    c = pd.DataFrame({"status": ["Конфликт"]})
    id1, new1 = data_snapshots.save_snapshot(c, "a", "hash1", 10)
    id2, new2 = data_snapshots.save_snapshot(c, "a", "hash1", 10)
    id3, new3 = data_snapshots.save_snapshot(c, "b", "hash2", 10)
    assert (id1, new1, id2, new2, id3, new3) == ("S001", True, "S001", False, "S002", True)


# ---- прогноз ---------------------------------------------------------------
def test_forecast_linear_series():
    assert forecast_next([1, 2, 3, 4]) == pytest.approx(5.0)
    assert forecast_next([5, 5, 5]) == pytest.approx(5.0)
    assert forecast_next([4, 2, 0]) == 0.0           # отрицательная нагрузка невозможна


def test_semester_order_and_next():
    assert sort_semesters(["Summer 2025", "Fall 2024", "Spring 2025", "Winter 2025"]) == \
        ["Fall 2024", "Winter 2025", "Spring 2025", "Summer 2025"]
    assert next_semester("Summer 2025") == "Fall 2025" and next_semester("Fall 2024") == "Winter 2025"
