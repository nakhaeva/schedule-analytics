"""Мероприятия университета (источник 5 из работы 2): загрузка и поиск
пересечений занятий с мероприятиями в одной аудитории."""
import pandas as pd

from data_analysis import COLUMNS
from data_processing import time_to_minutes, minutes_to_str


def load_events(path):
    """Читает CSV с мероприятиями и приводит данные к единому виду.

    Мероприятия повторяются еженедельно в указанный день недели.
    Пустое поле room означает, что мероприятие занимает весь корпус.
    """
    ev = pd.read_csv(path, dtype=str)   # номера аудиторий читаем как текст
    for col in ev.select_dtypes(include="object").columns:
        ev[col] = ev[col].str.strip()
    ev["day"] = ev["day"].str[:3].str.title()
    ev["start_min"] = time_to_minutes(ev["start_time"])
    ev["end_min"] = time_to_minutes(ev["end_time"])
    ev = ev.dropna(subset=["day", "start_min", "end_min"])
    ev = ev[ev["end_min"] > ev["start_min"]].copy()
    ev["building"] = ev["building_name"].str.split().str.join(" ").str.title()
    room = ev["room"].fillna("").astype(str).str.upper().str.replace(" ", "", regex=False)
    ev["room_id"] = ev["building"].str.cat(room, sep=" ").where(room != "")
    return ev.reset_index(drop=True)


def find_event_conflicts(df, events):
    """Занятия, которые проходят в аудитории (или корпусе) во время мероприятия."""
    ev = events[["event_id", "title", "day", "room_id", "building",
                 "start_min", "end_min"]].add_prefix("ev_").rename(columns={"ev_day": "day"})
    pairs = df.merge(ev, on="day")
    same_place = ((pairs["room_id"] == pairs["ev_room_id"])
                  | (pairs["ev_room_id"].isna() & (pairs["building"] == pairs["ev_building"])))
    overlap = ((pairs["start_min"] < pairs["ev_end_min"])
               & (pairs["ev_start_min"] < pairs["end_min"]))
    pairs = pairs[same_place & overlap].copy()
    if pairs.empty:
        return pd.DataFrame(columns=COLUMNS)

    pairs["type"] = "Занятие и мероприятие"
    pairs["severity"] = "Высокая"
    pairs["status"] = "Конфликт"
    pairs["resource"] = pairs["room_id"]
    pairs["session_id_a"] = pairs["session_id"]
    pairs["session_id_b"] = None
    pairs["course_a"] = pairs["course_code"]
    pairs["section_a"] = pairs["section"]
    pairs["course_b"] = pairs["ev_title"]          # в «занятии B» хранится название мероприятия
    pairs["section_b"] = "мероприятие"
    pairs["start"] = pairs["start_min"].map(minutes_to_str)
    pairs["end"] = pairs["end_min"].map(minutes_to_str)
    return pairs[COLUMNS]
