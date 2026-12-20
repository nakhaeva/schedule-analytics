"""Нагрузка преподавателей (мониторинг расписания преподавателей)."""
import pandas as pd

from config import DAYS


def calc_teacher_load(df, conflicts):
    """По каждому преподавателю: число занятий, часы в неделю, дни с занятиями,
    максимум занятий в день и число конфликтов с его участием."""
    hours = ((df["end_min"] - df["start_min"]).groupby(df["teacher"]).sum() / 60).round(1)
    sessions = df.groupby("teacher").size()
    days = df.groupby("teacher")["day"].nunique()
    per_day = df.groupby(["teacher", "semester", "day"]).size().groupby("teacher").max()
    real = conflicts[(conflicts["status"] == "Конфликт")
                     & (conflicts["type"] == "Конфликт преподавателя")]
    n_conf = real["resource"].value_counts()
    table = pd.DataFrame({"Занятий": sessions, "Часов": hours, "Дней": days,
                          "Макс. в день": per_day})
    table["Конфликтов"] = n_conf.reindex(table.index).fillna(0).astype(int)
    table = table.sort_values(["Конфликтов", "Часов"], ascending=False)
    return table.reset_index().rename(columns={"teacher": "Преподаватель"})
