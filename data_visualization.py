"""Модуль визуализации: графики (matplotlib) и выгрузка данных для Yandex DataLens."""
import os

import matplotlib
matplotlib.use("Agg")            # рисуем в файл, без окна
import matplotlib.pyplot as plt

from config import DAYS


def plot_conflicts_by_type(conflicts, out_dir):
    """Столбчатая диаграмма: число конфликтов по типам."""
    real = conflicts[conflicts["status"] == "Конфликт"]
    counts = real["type"].value_counts()
    plt.figure(figsize=(7, 4))
    plt.bar(counts.index, counts.values, color="#4C78A8")
    plt.title("Число конфликтов по типам")
    plt.ylabel("Количество")
    plt.xticks(rotation=15)
    plt.tight_layout()
    path = os.path.join(out_dir, "conflicts_by_type.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_top_resources(top, out_dir):
    """Горизонтальная диаграмма: ресурсы с наибольшим числом конфликтов."""
    plt.figure(figsize=(7, 4))
    plt.barh(top.index[::-1], top.values[::-1], color="#E45756")
    plt.title("Топ ресурсов по числу конфликтов")
    plt.xlabel("Количество конфликтов")
    plt.tight_layout()
    path = os.path.join(out_dir, "top_resources.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_heatmap(table, out_dir):
    """Тепловая карта: число занятий по дням недели и часам начала."""
    plt.figure(figsize=(8, 3.5))
    plt.imshow(table.values, cmap="YlOrRd", aspect="auto")
    plt.colorbar(label="Число занятий")
    plt.xticks(range(len(table.columns)), [f"{h}:00" for h in table.columns])
    plt.yticks(range(len(DAYS)), DAYS)
    plt.title("Загруженность: день недели x время начала")
    plt.tight_layout()
    path = os.path.join(out_dir, "heatmap.png")
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def export_for_datalens(df, conflicts, room_load, out_dir):
    """Сохраняет три CSV-файла, которые загружаются в Yandex DataLens."""
    # помечаем занятия, вовлечённые в конфликты
    real = conflicts[conflicts["status"] == "Конфликт"]
    bad_ids = set(real["session_id_a"].dropna()) | set(real["session_id_b"].dropna())

    sessions = df[["session_id", "semester", "day", "course_code", "section",
                   "teacher", "building", "room_id", "start_time", "end_time",
                   "capacity", "enrolled"]].copy()
    sessions["day_num"] = sessions["day"].map({d: i + 1 for i, d in enumerate(DAYS)})
    sessions["in_conflict"] = sessions["session_id"].isin(bad_ids).astype(int)

    files = {
        "sessions.csv": sessions,
        "conflicts.csv": conflicts,
        "room_load.csv": room_load,
    }
    paths = []
    for name, table in files.items():
        path = os.path.join(out_dir, name)
        table.to_csv(path, index=False, encoding="utf-8")
        paths.append(path)
    return paths
