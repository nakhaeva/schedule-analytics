"""Главный файл: вызывает функции из модулей по порядку."""
import os

from config import DATA_FILE, OUTPUT_DIR
from data_processing import prepare_data
from data_analysis import (find_conflicts, calc_metrics, calc_room_load,
                           top_resources, make_heatmap_table)
from data_visualization import (plot_conflicts_by_type, plot_top_resources,
                                plot_heatmap, export_for_datalens)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Обработка данных
    df, report = prepare_data(DATA_FILE)
    print("--- Отчёт о качестве данных ---")
    for name, value in report.items():
        print(f"{name}: {value}")

    # 2. Анализ данных
    conflicts = find_conflicts(df)
    metrics = calc_metrics(df, conflicts)
    room_load = calc_room_load(df)
    top = top_resources(conflicts)
    heatmap = make_heatmap_table(df)
    print("\n--- Показатели ---")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    # 3. Визуализация
    plot_conflicts_by_type(conflicts, OUTPUT_DIR)
    plot_top_resources(top, OUTPUT_DIR)
    plot_heatmap(heatmap, OUTPUT_DIR)
    files = export_for_datalens(df, conflicts, room_load, OUTPUT_DIR)
    print("\n--- Файлы для Yandex DataLens ---")
    for f in files:
        print(f)


if __name__ == "__main__":
    main()
