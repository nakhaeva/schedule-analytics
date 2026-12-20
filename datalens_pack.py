"""Подготовка CSV-витрин для Yandex DataLens."""
import os
import pandas as pd
from data_visualization import export_for_datalens
from gui_loader import DEMO_FILES, DEMO_EVENTS, run_analysis
from forecasting import build_training_data, train_compare, predict_next_week, run_backtest

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "datalens")


def export_pack(bundle, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    paths = export_for_datalens(bundle["sessions"], bundle["conflicts"], bundle["room_load"], out_dir)
    history = build_training_data(bundle["sessions"], bundle.get("events"))
    scores, best_name, _, _, _ = train_compare(history)
    backtest = run_backtest(history)
    forecast, _ = predict_next_week(bundle["sessions"], bundle.get("events"))
    for name, frame in (("teacher_forecast.csv", forecast),
                        ("model_comparison.csv", scores),
                        ("forecast_backtest.csv", backtest)):
        path = os.path.join(out_dir, name)
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    # Историческая динамика фактических пересечений по семестрам — без смешения
    # с классификационным прогнозом вероятности риска преподавателя.
    actual = (bundle["conflicts"].query("status == 'Конфликт'")
              .groupby("semester").size().rename("actual_conflicts").reset_index())
    actual.to_csv(os.path.join(out_dir, "conflicts_by_semester.csv"), index=False, encoding="utf-8-sig")
    paths.append(os.path.join(out_dir, "conflicts_by_semester.csv"))
    return paths


if __name__ == "__main__":
    name = list(DEMO_FILES)[0]
    result = run_analysis(DEMO_FILES[name], DEMO_EVENTS, name)
    for path in export_pack(result):
        print(path)
