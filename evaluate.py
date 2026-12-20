"""Оценка точности и эффективности системы. Запуск: python evaluate.py
Результаты (таблицы CSV, графики PNG, summary.json) сохраняются в папку eval_output."""
import json
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data_processing import prepare_data
from data_analysis import find_conflicts, calc_metrics, calc_room_load
from data_events import load_events, find_event_conflicts
from data_forecast import backtest, forecast_teacher_load, forecast_conflicts
from data_recommendations import recommend
from data_workload import calc_teacher_load
from eval_data import Schedule, build_dataset, norm_section, TYPES, SEMESTERS
from gui_charts import fig_count_by

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_output")


def full_conflicts(df, events):
    """Все конфликты, как в GUI: правила расписания + мероприятия."""
    c = find_conflicts(df)
    if events is not None:
        c = pd.concat([c, find_event_conflicts(df, events)], ignore_index=True)
    return c


def found_keys(conflicts, status="Конфликт"):
    """Найденные конфликты в виде ключей, сопоставимых с truth."""
    keys = {}
    for _, r in conflicts[conflicts["status"] == status].iterrows():
        a = (r["course_a"], norm_section(r["section_a"]))
        if r["type"] in ("Превышение вместимости", "Занятие и мероприятие"):
            ids = frozenset({a})
        else:
            ids = frozenset({a, (r["course_b"], norm_section(r["section_b"]))})
        keys.setdefault(r["type"], set()).add((r["semester"], r["day"], ids))
    return keys


def accuracy(seed=11):
    """Полнота и точность выявления на тестовом наборе с внесёнными пересечениями."""
    schedule, events, truth, streams, info = build_dataset(seed)
    tmp = tempfile.gettempdir()
    p_sch, p_ev = os.path.join(tmp, "eval_schedule.csv"), os.path.join(tmp, "eval_events.csv")
    schedule.to_csv(p_sch, index=False)
    events.to_csv(p_ev, index=False)

    df, dq = prepare_data(p_sch)
    ev = load_events(p_ev)
    conflicts = full_conflicts(df, ev)
    found = found_keys(conflicts)

    rows = []
    for typ in TYPES:
        expected = {(t["sem"], t["day"], t["ids"]) for t in truth if t["type"] == typ}
        got = found.get(typ, set())
        tp, fp, fn = len(expected & got), len(got - expected), len(expected - got)
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 1.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"Тип": typ, "Внесено": len(expected), "Найдено": len(got), "TP": tp,
                     "FP": fp, "FN": fn, "Точность": round(prec, 3),
                     "Полнота": round(rec, 3), "F1": round(f1, 3)})
    table = pd.DataFrame(rows)
    total = {k: int(table[k].sum()) for k in ("Внесено", "Найдено", "TP", "FP", "FN")}

    allowed = found_keys(conflicts, "Допустимое совпадение")
    allowed_pairs = {ids for typ in allowed.values() for (_, _, ids) in typ}
    streams_ok = sum(1 for s in streams if s in allowed_pairs)

    dq_expected = {"Удалено строк с пропусками": info["пропуски"], "Удалено дубликатов": info["дубликаты"],
                   "Удалено со служебными значениями (TBA, Online)": info["служебные"],
                   "Удалено с неверным временем": info["время"]}
    dq_ok = all(dq[k] == v for k, v in dq_expected.items())
    return {"table": table, "total": total, "streams": len(streams), "streams_ok": streams_ok,
            "traps": info["ловушки"], "dq": dq, "dq_expected": dq_expected, "dq_ok": dq_ok,
            "df": df, "events": ev, "conflicts": conflicts, "n_rows": len(schedule)}


def check_recommendations(df, events, conflicts, limit=None):
    """Применяет первый вариант переноса к каждому конфликту и проверяет результат."""
    real = conflicts[conflicts["status"] == "Конфликт"].copy()
    real["session_id_a"] = pd.to_numeric(real["session_id_a"])
    before = len(real)
    rows = []
    for idx, c in real.iloc[:limit].iterrows():
        s, opts = recommend(df, c, events)
        if opts.empty:
            rows.append({"Тип": c["type"], "Есть вариант": False, "Устранён": False, "Новых": 0})
            continue
        o = opts.iloc[0]
        d2 = df.copy()
        m = d2["session_id"] == s["session_id"]
        start, end = o["Время"].split("-")
        h1, m1 = map(int, start.split(":")); h2, m2 = map(int, end.split(":"))
        d2.loc[m, ["start_min", "end_min"]] = [h1 * 60 + m1, h2 * 60 + m2]
        d2.loc[m, "room_id"] = o["Аудитория"]
        d2.loc[m, "building"] = df.loc[df["room_id"] == o["Аудитория"], "building"].iloc[0]
        d2.loc[m, "capacity"] = o["Вместимость"]
        after = full_conflicts(d2, events)
        n_after = int((after["status"] == "Конфликт").sum())
        # конфликт устранён, если число конфликтов уменьшилось и новых не появилось
        rows.append({"Тип": c["type"], "Есть вариант": True, "Устранён": n_after <= before - 1,
                     "Новых": max(0, n_after - (before - 1))})
    res = pd.DataFrame(rows)
    return res


def performance(sizes=(250, 1000, 5000, 20000)):
    """Время работы цикла на расписаниях разного размера (без конфликтов)."""
    rows = []
    for n in sizes:
        sch = Schedule(5, n_teachers=max(30, n // 6), room_mult=max(1, n // 500))
        made = sch.make_base(n)
        path = os.path.join(tempfile.gettempdir(), f"perf_{n}.csv")
        pd.DataFrame(sch.rows).to_csv(path, index=False)
        t0 = time.perf_counter()
        df, _ = prepare_data(path)
        t1 = time.perf_counter()
        conflicts = find_conflicts(df)
        calc_metrics(df, conflicts); calc_room_load(df); calc_teacher_load(df, conflicts)
        t2 = time.perf_counter()
        forecast_teacher_load(df)
        t3 = time.perf_counter()
        conflicts_demo = pd.DataFrame({"status": ["Конфликт"], "type": ["t"], "semester": ["s"]})
        fig_count_by(conflicts_demo, "type", "x").to_json()
        t4 = time.perf_counter()
        rows.append({"Занятий в файле": made, "Строк после разворачивания дней": len(df),
                     "Обработка, с": round(t1 - t0, 2), "Анализ, с": round(t2 - t1, 2),
                     "Прогноз, с": round(t3 - t2, 2), "График, с": round(t4 - t3, 3),
                     "Всего, с": round(t4 - t0, 2)})
    return pd.DataFrame(rows)


def forecast_check():
    """Проверка прогнозного модуля на демонстрационных данных."""
    df, _ = prepare_data(os.path.join(os.path.dirname(OUT), "data", "demo_schedule.csv"))
    ev = load_events(os.path.join(os.path.dirname(OUT), "data", "demo_events.csv"))
    c = full_conflicts(df, ev)
    series, nxt, val = forecast_conflicts(c, df)
    return backtest(df, c), series, nxt, val, forecast_teacher_load(df)


def make_charts(acc, perf, bt):
    t = acc["table"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(t)); w = 0.38
    ax.bar([i - w / 2 for i in x], t["Точность"], w, label="Точность (precision)", color="#4C78A8")
    ax.bar([i + w / 2 for i in x], t["Полнота"], w, label="Полнота (recall)", color="#F58518")
    ax.set_xticks(list(x)); ax.set_xticklabels([s.replace(" ", "\n", 1) for s in t["Тип"]], fontsize=8)
    ax.set_ylim(0, 1.1); ax.set_title("Точность и полнота выявления пересечений"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "precision_recall.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(perf["Строк после разворачивания дней"], perf["Всего, с"], marker="o", color="#E45756")
    ax.set_xscale("log"); ax.set_xlabel("Строк после разворачивания дней"); ax.set_ylabel("Время цикла, с")
    ax.set_title("Время работы цикла «обработка → анализ → прогноз»"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "performance.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(bt["Метод"], bt["MAE нагрузки, ч/нед"], color=["#4C78A8", "#72B7B2", "#B279A2"])
    ax.set_ylabel("MAE, часов в неделю"); ax.set_title("Ошибка прогноза нагрузки преподавателей")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "forecast_backtest.png"), dpi=150); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    acc = accuracy()
    print("--- Точность выявления ---")
    print(acc["table"].to_string(index=False))
    print("Итого:", acc["total"])
    print(f"Поточные лекции распознаны как допустимые: {acc['streams_ok']} из {acc['streams']}")
    print("Контроль качества совпал с внесёнными ошибками:", acc["dq_ok"])

    rec = check_recommendations(acc["df"], acc["events"], acc["conflicts"])
    rec_sum = rec.groupby("Тип").agg(Конфликтов=("Тип", "size"), Есть_вариант=("Есть вариант", "sum"),
                                     Устранено=("Устранён", "sum"), Новых=("Новых", "sum")).reset_index()
    print("\n--- Рекомендации ---"); print(rec_sum.to_string(index=False))

    perf = performance()
    print("\n--- Производительность ---"); print(perf.to_string(index=False))

    bt, series, nxt, val, fc = forecast_check()
    print("\n--- Прогноз (проверка на последнем семестре) ---"); print(bt.to_string(index=False))

    acc["table"].to_csv(os.path.join(OUT, "metrics_by_type.csv"), index=False, encoding="utf-8")
    rec_sum.to_csv(os.path.join(OUT, "recommendations.csv"), index=False, encoding="utf-8")
    perf.to_csv(os.path.join(OUT, "performance.csv"), index=False, encoding="utf-8")
    bt.to_csv(os.path.join(OUT, "forecast_backtest.csv"), index=False, encoding="utf-8")
    make_charts(acc, perf, bt)
    summary = {"total": acc["total"], "streams": [acc["streams_ok"], acc["streams"]],
               "traps": acc["traps"], "dq_ok": acc["dq_ok"], "rows": acc["n_rows"],
               "forecast_next": [nxt, round(val, 1)], "series": series.to_dict(),
               "overload_flagged": int((fc["Риск перегрузки"] == "Да").sum()), "teachers": len(fc)}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=int)


if __name__ == "__main__":
    main()
