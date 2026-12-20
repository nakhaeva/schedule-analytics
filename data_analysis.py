"""Модуль анализа данных: поиск конфликтов, показатели, загруженность."""
import pandas as pd

from config import DAYS, DAY_START, DAY_END
from data_processing import minutes_to_str

COLUMNS = ["type", "severity", "status", "resource", "semester", "day",
           "session_id_a", "session_id_b", "course_a", "section_a",
           "course_b", "section_b", "start", "end"]


def find_overlaps(df, resource_col, conflict_type):
    """Ищет пары занятий, которые используют один ресурс одновременно.

    resource_col - столбец ресурса: 'teacher' или 'room_id'.
    """
    cols = ["session_id", "semester", "day", "course_code", "section",
            "teacher", "room_id", "start_min", "end_min"]
    a = df[cols].assign(resource=df[resource_col])

    # все пары занятий одного ресурса в один день одного семестра
    pairs = a.merge(a, on=["semester", "day", "resource"], suffixes=("_a", "_b"))
    pairs = pairs[pairs["session_id_a"] < pairs["session_id_b"]]

    # интервалы пересекаются: начало одного раньше конца другого и наоборот
    overlap = ((pairs["start_min_a"] < pairs["end_min_b"])
               & (pairs["start_min_b"] < pairs["end_min_a"]))
    pairs = pairs[overlap].copy()
    if pairs.empty:
        return pd.DataFrame(columns=COLUMNS)

    # допустимое совпадение: поточная лекция (тот же курс, преподаватель, аудитория)
    same = ((pairs["course_code_a"] == pairs["course_code_b"])
            & (pairs["teacher_a"] == pairs["teacher_b"])
            & (pairs["room_id_a"] == pairs["room_id_b"]))
    pairs["status"] = same.map({True: "Допустимое совпадение", False: "Конфликт"})

    pairs["type"] = conflict_type
    pairs["severity"] = "Высокая"
    pairs["course_a"] = pairs["course_code_a"]
    pairs["course_b"] = pairs["course_code_b"]
    pairs["start"] = pairs["start_min_a"].map(minutes_to_str)
    pairs["end"] = pairs["end_min_a"].map(minutes_to_str)
    return pairs[COLUMNS]


def find_capacity_issues(df):
    """Занятия, на которые записано больше студентов, чем мест в аудитории."""
    bad = df[df["enrolled"] > df["capacity"]].copy()
    bad["type"] = "Превышение вместимости"
    bad["severity"] = "Низкая"
    bad["status"] = "Конфликт"
    bad["resource"] = bad["room_id"]
    bad["session_id_a"] = bad["session_id"]
    bad["session_id_b"] = None
    bad["course_a"] = bad["course_code"]
    bad["section_a"] = bad["section"]
    bad["course_b"] = None
    bad["section_b"] = None
    bad["start"] = bad["start_min"].map(minutes_to_str)
    bad["end"] = bad["end_min"].map(minutes_to_str)
    return bad[COLUMNS]


def find_conflicts(df):
    """Объединяет все правила в одну таблицу конфликтов."""
    parts = [
        find_overlaps(df, "teacher", "Конфликт преподавателя"),
        find_overlaps(df, "room_id", "Конфликт аудитории"),
        find_capacity_issues(df),
    ]
    return pd.concat(parts, ignore_index=True)


def calc_metrics(df, conflicts):
    """Считает основные показатели по найденным конфликтам."""
    real = conflicts[conflicts["status"] == "Конфликт"]
    involved = set(real["session_id_a"].dropna()) | set(real["session_id_b"].dropna())
    return {
        "Всего занятий (с учётом дней)": len(df),
        "Найдено конфликтов": len(real),
        "Допустимых совпадений": int((conflicts["status"] != "Конфликт").sum()),
        "Занятий вовлечено в конфликты": len(involved),
        "Доля вовлечённых занятий, %": round(100 * len(involved) / len(df), 1),
        "По типам": real["type"].value_counts().to_dict(),
    }


def calc_room_load(df):
    """Загруженность аудиторий: доля занятых часов от учебного времени."""
    busy = (df["end_min"] - df["start_min"]).groupby(df["room_id"]).sum()
    available = len(DAYS) * (DAY_END - DAY_START) * df["semester"].nunique()
    load = pd.DataFrame({"busy_hours": (busy / 60).round(1),
                         "load_percent": (100 * busy / available).round(1)})
    return load.sort_values("load_percent", ascending=False).reset_index()


def top_resources(conflicts, n=10):
    """Ресурсы (аудитории и преподаватели) с наибольшим числом конфликтов."""
    real = conflicts[(conflicts["status"] == "Конфликт")
                     & (conflicts["type"] != "Превышение вместимости")]
    return real["resource"].value_counts().head(n)


def make_heatmap_table(df):
    """Таблица 'день недели x час начала' с числом занятий."""
    table = df.pivot_table(index="day", columns=df["start_min"] // 60,
                           values="session_id", aggfunc="count", fill_value=0)
    return table.reindex(DAYS, fill_value=0)
