"""GUI: запуск полного цикла анализа и подготовка данных для панели.

Здесь нет вычислений - только вызовы функций из модулей обработки и анализа."""
import hashlib
import os
import tempfile

import pandas as pd

from data_processing import prepare_data
from data_analysis import (find_conflicts, calc_metrics, calc_room_load,
                           make_heatmap_table)
from data_events import load_events, find_event_conflicts
from data_workload import calc_teacher_load
from data_snapshots import save_snapshot
from source_connectors import fetch_events, record_ingestion, save_schedule_version, persist_events_incremental, RAW

BASE = os.path.dirname(os.path.abspath(__file__))
DEMO_FILES = {
    "Срез 1 (demo_schedule.csv)": os.path.join(BASE, "data", "demo_schedule.csv"),
    "Срез 2 (demo_schedule_v2.csv)": os.path.join(BASE, "data", "demo_schedule_v2.csv"),
}
DEMO_EVENTS = os.path.join(BASE, "data", "demo_events.csv")


def save_upload(uploaded_file):
    """Сохраняет файл, загруженный через окно браузера, во временную папку."""
    path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return path


def file_checksum(*paths, extra_data=""):
    """Контрольная сумма файлов и полезной нагрузки API для идемпотентных срезов."""
    digest = hashlib.sha256()
    if extra_data:
        digest.update(str(extra_data).encode("utf-8"))
    for path in paths:
        if path:
            with open(path, "rb") as f:
                digest.update(f.read())
    return digest.hexdigest()


def enrich_conflicts(df, conflicts):
    """Добавляет к таблице конфликтов сведения о занятиях: корпус, подразделение,
    преподавателей, аудитории и время."""
    c = conflicts.copy()
    c["session_id_a"] = pd.to_numeric(c["session_id_a"]).astype("Int64")
    c["session_id_b"] = pd.to_numeric(c["session_id_b"]).astype("Int64")
    s = df.set_index("session_id")
    for col, name in (("building", "building"), ("department", "department")):
        c[name] = c["session_id_a"].map(s[col])
    for suffix in ("a", "b"):
        c[f"teacher_{suffix}"] = c[f"session_id_{suffix}"].map(s["teacher"])
        c[f"room_{suffix}"] = c[f"session_id_{suffix}"].map(s["room_id"])
    c["time"] = c["start"] + "-" + c["end"]
    for col in ("section_a", "section_b", "course_b"):       # единый текстовый тип столбцов
        c[col] = c[col].fillna("").astype(str)
    return c


def run_analysis(schedule_path, events_path=None, source_name=""):
    """Полный цикл: подготовка данных -> анализ -> срез. Возвращает словарь с результатами."""
    # 1. Получение разнородных источников: табличное расписание и Mock HTTP API мероприятий.
    df, dq_report = prepare_data(schedule_path)
    api_events, api_source, api_status = fetch_events()
    new_api_events = persist_events_incremental(api_events)
    record_ingestion(api_source, "успешно" if not api_events.empty else "ошибка/пусто",
                     new_api_events, payload_path=RAW / "events_latest.json",
                     detail=f"{api_status}; новых записей: {new_api_events}")
    # Сохраняем уникальную версию нормализованного расписания; повторный импорт
    # того же содержимого не создаёт дубликат (SHA-256).
    version_id, version_is_new = save_schedule_version(df, source_name or "schedule_csv")
    # подразделение определяется по буквенной части кода курса (CS101 -> CS)
    df["department"] = df["course_code"].str.extract(r"^([A-Za-zА-Яа-я]+)")[0].str.upper()

    # 2. анализ данных
    conflicts = find_conflicts(df)
    events_parts = []
    if not api_events.empty:
        try:
            # API JSON приводится к формату, который уже поддерживает data_events.py.
            api_frame = api_events.rename(columns={"building": "building_name"})
            if "room" not in api_frame: api_frame["room"] = ""
            if "cancels_classes" not in api_frame: api_frame["cancels_classes"] = "no"
            tmp_api = os.path.join(tempfile.gettempdir(), "schedule_analytics_api_events.csv")
            api_frame.to_csv(tmp_api, index=False)
            events_parts.append(load_events(tmp_api))
        except Exception as exc:
            record_ingestion("mock_api_normalization", "ошибка", len(api_events), detail=str(exc))
    if events_path:
        events_parts.append(load_events(events_path))
    events = pd.concat(events_parts, ignore_index=True).drop_duplicates() if events_parts else None
    if events is not None:
        conflicts = pd.concat([conflicts, find_event_conflicts(df, events)], ignore_index=True)
    conflicts = enrich_conflicts(df, conflicts)

    real = conflicts[conflicts["status"] == "Конфликт"]
    bad_ids = set(real["session_id_a"].dropna()) | set(real["session_id_b"].dropna())
    df["in_conflict"] = df["session_id"].isin(bad_ids).astype(int)

    # 3. срез (журнал загрузок)
    checksum = file_checksum(schedule_path, events_path,
                             extra_data=api_events.to_json(orient="records", force_ascii=False))
    snapshot_id, is_new = save_snapshot(conflicts, source_name, checksum, len(df))

    return {
        "sessions": df,
        "conflicts": conflicts,
        "events": events,
        "dq_report": dq_report,
        "metrics": calc_metrics(df, conflicts),
        "room_load": calc_room_load(df),
        "teacher_load": calc_teacher_load(df, conflicts),
        "heatmap": make_heatmap_table(df),
        "snapshot_id": snapshot_id,
        "snapshot_is_new": is_new,
        "source_name": source_name,
        "schedule_version_id": version_id,
        "schedule_version_is_new": version_is_new,
        "events_source": api_source,
        "events_source_status": api_status,
    }
