"""Демонстрационный прогон системы: графики, отчёт XLSX и ключевые числа.
Запуск: python make_demo_report.py  (результаты в папках eval_output/demo и reports)"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_analysis import top_resources, make_heatmap_table
from data_forecast import forecast_conflicts, forecast_teacher_load, backtest
from data_recommendations import recommend
from data_visualization import plot_conflicts_by_type, plot_top_resources, plot_heatmap
from gui_export import to_xlsx_bytes
from gui_loader import DEMO_FILES, DEMO_EVENTS, run_analysis
from gui_pages import conflicts_table
from datalens_pack import export_pack

BASE = os.path.dirname(os.path.abspath(__file__))
DEMO_OUT = os.path.join(BASE, "eval_output", "demo")
REPORTS = os.path.join(BASE, "reports")


def forecast_figure(series, next_label, value, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(list(series.index), series.values, marker="o", color="#4C78A8", label="Факт")
    ax.plot([series.index[-1], next_label], [series.values[-1], value], marker="o", ls="--",
            color="#E45756", label="Прогноз")
    ax.set_title("Число конфликтов по семестрам и прогноз"); ax.set_ylabel("Число конфликтов")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    os.makedirs(DEMO_OUT, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    names = list(DEMO_FILES)
    b1 = run_analysis(DEMO_FILES[names[0]], DEMO_EVENTS, names[0])
    s, c = b1["sessions"], b1["conflicts"]
    real = c[c["status"] == "Конфликт"]

    plot_conflicts_by_type(c, DEMO_OUT)
    plot_top_resources(top_resources(c), DEMO_OUT)
    plot_heatmap(make_heatmap_table(s), DEMO_OUT)
    series, nxt, val = forecast_conflicts(c, s)
    forecast_figure(series, nxt, val, os.path.join(DEMO_OUT, "forecast.png"))

    fc = forecast_teacher_load(s)
    bt = backtest(s, c)
    table = conflicts_table(c, s)
    sheets = {"Конфликты": table,
              "Показатели": pd.DataFrame([(k, v) for k, v in b1["metrics"].items() if k != "По типам"],
                                         columns=["Показатель", "Значение"]),
              "Загруженность аудиторий": b1["room_load"],
              "Нагрузка преподавателей": b1["teacher_load"],
              "Прогноз": fc, "Точность прогноза": bt}
    with open(os.path.join(REPORTS, "demo_report.xlsx"), "wb") as f:
        f.write(to_xlsx_bytes(sheets))
    export_pack(b1)

    first = real[real["type"] == "Конфликт аудитории"].iloc[0]
    _, options = recommend(s, first, b1["events"])
    top = real.assign(res=real["resource"]).groupby(["type", "res"]).size().sort_values(ascending=False)
    json.dump({
        "metrics": {k: v for k, v in b1["metrics"].items()},
        "by_type": real["type"].value_counts().to_dict(),
        "by_severity": real["severity"].value_counts().to_dict(),
        "by_building": real["building"].value_counts().to_dict(),
        "by_semester": series.to_dict(), "forecast": [nxt, round(val, 1)],
        "allowed": int((c["status"] != "Конфликт").sum()),
        "dq": b1["dq_report"], "events": len(b1["events"]),
        "event_conflicts": int((real["type"] == "Занятие и мероприятие").sum()),
        "top_room_load": b1["room_load"].head(3).to_dict("records"),
        "top_teachers": b1["teacher_load"].head(3).to_dict("records"),
        "first_conflict": {k: str(first[k]) for k in ("type", "resource", "semester", "day", "time", "course_a", "course_b")},
        "options": options.to_dict("records"),
        "sample": table[table["Статус"] == "Конфликт"].head(6).to_dict("records"),
        "top_resources": top.head(5).reset_index().values.tolist(),
        "overload": int((fc["Риск перегрузки"] == "Да").sum()), "teachers": len(fc),
        "fc_top": fc.head(5).to_dict("records"),
    }, open(os.path.join(DEMO_OUT, "demo_numbers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("готово:", sorted(os.listdir(DEMO_OUT)), sorted(os.listdir(REPORTS)))


if __name__ == "__main__":
    main()
