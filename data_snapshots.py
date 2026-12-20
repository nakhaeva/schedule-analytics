"""Срезы расписания: сохранение результатов каждого запуска и сравнение двух срезов."""
import os
from datetime import datetime

import pandas as pd

SNAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshots")
INDEX_FILE = os.path.join(SNAP_DIR, "ingestion_log.csv")
LOG_COLUMNS = ["snapshot_id", "created", "source", "checksum", "sessions", "conflicts"]
KEY = ["type", "resource", "semester", "day", "start", "course_a", "section_a",
       "course_b", "section_b", "teacher_a", "teacher_b"]


def list_snapshots():
    """Журнал загрузок: по одной строке на каждый срез."""
    if not os.path.exists(INDEX_FILE):
        return pd.DataFrame(columns=LOG_COLUMNS)
    return pd.read_csv(INDEX_FILE, dtype={"checksum": str})


def save_snapshot(conflicts, source, checksum, sessions_count):
    """Сохраняет срез. Если данные не менялись (та же контрольная сумма),
    новый срез не создаётся - возвращается идентификатор прежнего (идемпотентность)."""
    log = list_snapshots()
    same = log[log["checksum"] == checksum]
    if not same.empty:
        return same.iloc[0]["snapshot_id"], False
    os.makedirs(SNAP_DIR, exist_ok=True)
    snapshot_id = f"S{len(log) + 1:03d}"
    conflicts.to_csv(os.path.join(SNAP_DIR, f"{snapshot_id}.csv"), index=False)
    real = int((conflicts["status"] == "Конфликт").sum())
    row = pd.DataFrame([[snapshot_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                         source, checksum, sessions_count, real]], columns=LOG_COLUMNS)
    pd.concat([log, row], ignore_index=True).to_csv(INDEX_FILE, index=False)
    return snapshot_id, True


def load_snapshot(snapshot_id):
    return pd.read_csv(os.path.join(SNAP_DIR, f"{snapshot_id}.csv"))


def compare_snapshots(id_old, id_new):
    """Возвращает таблицы новых и устранённых конфликтов между двумя срезами."""
    def real(snapshot_id):
        data = load_snapshot(snapshot_id)
        data = data[data["status"] == "Конфликт"].copy()
        data[KEY] = data[KEY].fillna("").astype(str)
        return data.drop_duplicates(subset=KEY)

    old, new = real(id_old), real(id_new)
    merged = old[KEY].merge(new[KEY], on=KEY, how="outer", indicator=True)
    resolved = merged[merged["_merge"] == "left_only"].drop(columns="_merge")
    appeared = merged[merged["_merge"] == "right_only"].drop(columns="_merge")
    return appeared, resolved, len(old), len(new)
