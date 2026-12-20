"""Рекомендации по устранению конфликтов: свободные аудитории и интервалы времени."""
import pandas as pd

from config import DAY_START, DAY_END
from data_processing import minutes_to_str

STEP = 30            # шаг перебора времени начала, минут


def _is_busy(rows, start, end):
    """True, если среди занятий rows есть пересекающееся с интервалом start-end."""
    if rows.empty:
        return False
    return bool(((rows["start_min"] < end) & (start < rows["end_min"])).any())


def recommend(df, conflict, events=None, n=5):
    """Подбирает до n вариантов переноса конфликтующего занятия.

    Переносится второе занятие пары (для вместимости и мероприятий - само занятие).
    Вариант подходит, если в тот же день и семестр свободны преподаватель и аудитория
    (той же корпус, вместимость не меньше записи студентов, нет мероприятия).
    Варианты упорядочены по близости к исходному времени.
    """
    sid = conflict["session_id_b"]
    if pd.isna(sid):
        sid = conflict["session_id_a"]
    s = df[df["session_id"] == sid].iloc[0]
    length = s["end_min"] - s["start_min"]

    # аудитории того же корпуса с достаточной вместимостью
    rooms = df.groupby("room_id").agg(capacity=("capacity", "max"),
                                      building=("building", "first"))
    rooms = rooms[(rooms["building"] == s["building"])
                  & (rooms["capacity"] >= s["enrolled"])]

    day_rows = df[(df["semester"] == s["semester"]) & (df["day"] == s["day"])
                  & (df["session_id"] != s["session_id"])]
    teacher_rows = day_rows[day_rows["teacher"] == s["teacher"]]
    day_events = pd.DataFrame()
    if events is not None and not events.empty:
        day_events = events[events["day"] == s["day"]]

    options = []
    for start in range(DAY_START, DAY_END - length + 1, STEP):
        end = start + length
        if _is_busy(teacher_rows, start, end):
            continue
        for room_id in rooms.index:
            if _is_busy(day_rows[day_rows["room_id"] == room_id], start, end):
                continue
            if not day_events.empty:
                here = day_events[(day_events["room_id"] == room_id)
                                  | (day_events["room_id"].isna()
                                     & (day_events["building"] == s["building"]))]
                if _is_busy(here, start, end):
                    continue
            options.append({
                "Аудитория": room_id,
                "День": s["day"],
                "Время": f"{minutes_to_str(start)}-{minutes_to_str(end)}",
                "Вместимость": int(rooms.loc[room_id, "capacity"]),
                "Сдвиг, мин": int(start - s["start_min"]),
                "_sort": (abs(start - s["start_min"]), room_id != s["room_id"]),
            })
    options.sort(key=lambda o: o["_sort"])
    for o in options:
        del o["_sort"]
    return s, pd.DataFrame(options[:n])
