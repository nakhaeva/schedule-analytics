"""Прогнозный модуль: оценка нагрузки преподавателей и числа конфликтов
на следующий семестр по динамике предыдущих семестров."""
import numpy as np
import pandas as pd

SEASONS = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}
SEASON_NAMES = {v: k for k, v in SEASONS.items()}
OVERLOAD_HOURS = 12          # порог перегрузки: часов занятий в неделю (настраивается в GUI)
METHODS = {"trend": "Линейный тренд", "last": "Последнее значение", "mean": "Среднее"}


def semester_key(label):
    """'Fall 2024' -> число для сортировки семестров по времени."""
    season, year = label.split()
    return int(year) * 4 + SEASONS[season]


def sort_semesters(labels):
    """Семестры в хронологическом порядке (Fall 2024, Winter 2025, Spring 2025, ...)."""
    return sorted(labels, key=semester_key)


def next_semester(label):
    """Название семестра, следующего за указанным."""
    k = semester_key(label) + 1
    return f"{SEASON_NAMES[k % 4]} {k // 4}"


def forecast_next(values, method="trend"):
    """Прогноз следующего значения ряда одним из трёх методов."""
    y = np.asarray(values, dtype=float)
    if method == "last":
        return float(y[-1])
    if method == "mean" or len(y) < 3:         # для тренда нужно минимум три точки
        return float(y.mean())
    slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
    return float(max(0.0, slope * len(y) + intercept))


def teacher_hours_by_semester(sessions):
    """Часы занятий в неделю: строки - преподаватели, столбцы - семестры по порядку."""
    hours = (sessions["end_min"] - sessions["start_min"]) / 60
    table = hours.groupby([sessions["teacher"], sessions["semester"]]).sum().unstack(fill_value=0)
    return table[sort_semesters(table.columns)]


def forecast_teacher_load(sessions, threshold=OVERLOAD_HOURS):
    """Таблица прогноза нагрузки каждого преподавателя на следующий семестр."""
    table = teacher_hours_by_semester(sessions)
    last = table.columns[-1]
    result = table.round(1).copy()
    result["Прогноз"] = [round(forecast_next(row), 1) for row in table.values]
    result["Изменение"] = (result["Прогноз"] - table[last]).round(1)
    result["Риск перегрузки"] = np.where(result["Прогноз"] > threshold, "Да", "Нет")
    result.columns = [str(c) for c in result.columns]
    return result.sort_values("Прогноз", ascending=False).reset_index().rename(
        columns={"teacher": "Преподаватель"})


def conflicts_by_semester(conflicts, semesters):
    """Число действительных конфликтов в каждом семестре."""
    real = conflicts[conflicts["status"] == "Конфликт"]
    counts = real["semester"].value_counts()
    return pd.Series([int(counts.get(s, 0)) for s in semesters], index=semesters)


def forecast_conflicts(conflicts, sessions):
    """Ряд конфликтов по семестрам и прогноз на следующий семестр."""
    series = conflicts_by_semester(conflicts, sort_semesters(sessions["semester"].unique()))
    return series, next_semester(series.index[-1]), forecast_next(series.values)


def backtest(sessions, conflicts):
    """Проверка точности: прогнозируем последний семестр по предыдущим и сравниваем
    с фактом. Возвращает таблицу ошибок трёх методов."""
    table = teacher_hours_by_semester(sessions)
    series = conflicts_by_semester(conflicts, list(table.columns))
    rows = []
    for key, name in METHODS.items():
        pred = np.array([forecast_next(r[:-1], key) for r in table.values])
        mae = float(np.abs(pred - table.values[:, -1]).mean())
        conf_pred = forecast_next(series.values[:-1], key)
        rows.append({"Метод": name, "MAE нагрузки, ч/нед": round(mae, 2),
                     "Прогноз конфликтов": round(conf_pred, 1),
                     "Факт конфликтов": int(series.values[-1]),
                     "Ошибка по конфликтам": round(abs(conf_pred - series.values[-1]), 1)})
    return pd.DataFrame(rows)
