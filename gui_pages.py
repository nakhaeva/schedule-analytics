"""GUI: страницы панели. Каждая страница - отдельная функция."""
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path
from scenarios import PRESETS, LIMITS, LABELS, run_scenario, compare_presets
from backtest_full import run_full_backtest

from config import DAYS
from data_analysis import calc_metrics, make_heatmap_table, top_resources
from data_forecast import (OVERLOAD_HOURS, forecast_teacher_load, forecast_conflicts,
                           backtest)
from forecasting import (build_training_data, train_compare, predict_next_week,
                         run_backtest)
from source_connectors import fetch_weather, record_ingestion, persist_weather_incremental, RAW
from data_recommendations import recommend
from data_snapshots import list_snapshots, compare_snapshots
from gui_charts import (fig_count_by, fig_severity, fig_heatmap, make_conflict_heatmap,
                        fig_timeline, fig_top, fig_events_by_day, fig_conflict_forecast)
from gui_export import anonymize_teachers, to_csv_bytes, to_xlsx_bytes
from gui_loader import DEMO_FILES, DEMO_EVENTS, run_analysis, save_upload

PAGES = ["Обзор", "Перечень конфликтов", "Загруженность", "Рекомендации",
         "Мероприятия и погода", "Качество данных и срезы"]

DISPLAY = {"type": "Тип", "severity": "Критичность", "status": "Статус",
           "resource": "Ресурс", "semester": "Семестр", "day": "День", "time": "Время",
           "course_a": "Курс A", "section_a": "Секция A", "teacher_a": "Преподаватель A",
           "room_a": "Аудитория A", "course_b": "Курс B / мероприятие",
           "section_b": "Секция B", "teacher_b": "Преподаватель B", "room_b": "Аудитория B",
           "building": "Корпус", "department": "Подразделение"}


def show_chart(fig):
    st.plotly_chart(fig, width="stretch")


def show_table(table):
    st.dataframe(table, width="stretch", hide_index=True)


def conflicts_table(conflicts, sessions, anonymize=False):
    """Таблица конфликтов для показа и выгрузки (с русскими названиями столбцов)."""
    c = anonymize_teachers(conflicts, sessions) if anonymize else conflicts
    return c[list(DISPLAY)].rename(columns=DISPLAY)


# --------------------------------------------------------------------------
# Боковая панель: загрузка данных и запуск анализа
# --------------------------------------------------------------------------
def render_data_controls():
    st.sidebar.subheader("1. Данные")
    mode = st.sidebar.radio("Источник расписания", ["Демо-данные", "Свой CSV-файл"])
    schedule_path, events_path, source = None, None, ""
    if mode == "Демо-данные":
        name = st.sidebar.selectbox("Срез расписания", list(DEMO_FILES))
        schedule_path, source = DEMO_FILES[name], name
        if st.sidebar.checkbox("Подключить мероприятия", value=True):
            events_path = DEMO_EVENTS
    else:
        up = st.sidebar.file_uploader("Файл расписания (CSV)", type="csv")
        up_ev = st.sidebar.file_uploader("Файл мероприятий (CSV, необязательно)", type="csv")
        if up is not None:
            schedule_path, source = save_upload(up), up.name
        if up_ev is not None:
            events_path = save_upload(up_ev)

    st.sidebar.subheader("2. Анализ")
    if st.sidebar.button("▶ Запустить анализ", type="primary",
                         disabled=schedule_path is None):
        try:
            with st.spinner("Идёт анализ расписания..."):
                st.session_state["bundle"] = run_analysis(schedule_path, events_path, source)
            st.session_state["run_id"] += 1
        except Exception as error:                      # неверный формат файла и т.п.
            st.sidebar.error(f"Не удалось выполнить анализ: {type(error).__name__}: {error}")
    if schedule_path is None:
        st.sidebar.info("Загрузите файл расписания.")


# --------------------------------------------------------------------------
# Страница 1. Обзор
# --------------------------------------------------------------------------
def page_overview(sessions, conflicts):
    m = calc_metrics(sessions, conflicts)
    real = conflicts[conflicts["status"] == "Конфликт"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Занятий (с учётом дней)", m["Всего занятий (с учётом дней)"])
    c2.metric("Конфликтов", m["Найдено конфликтов"])
    c3.metric("Доля вовлечённых занятий", f'{m["Доля вовлечённых занятий, %"]} %')
    c4.metric("Критичных (высокая)", int((real["severity"] == "Высокая").sum()))
    if real.empty:
        st.success("При выбранных фильтрах конфликтов нет.")
        return
    left, right = st.columns(2)
    with left:
        show_chart(fig_count_by(conflicts, "type", "Конфликты по типам"))
        show_chart(fig_count_by(conflicts, "day", "Конфликты по дням недели", DAYS, "#F58518"))
    with right:
        show_chart(fig_count_by(conflicts, "building", "Конфликты по корпусам", color="#54A24B"))
        show_chart(fig_severity(conflicts))
    show_chart(fig_count_by(conflicts, "semester", "Конфликты по семестрам", color="#B279A2"))


# --------------------------------------------------------------------------
# Страница 2. Перечень конфликтов
# --------------------------------------------------------------------------
def page_conflicts(sessions, conflicts):
    c1, c2, c3 = st.columns(3)
    show_allowed = c1.checkbox("Показывать допустимые совпадения")
    anonymize = c2.checkbox("Заменить фамилии идентификаторами")
    query = c3.text_input("Поиск по ресурсу (аудитория или преподаватель)")
    c = conflicts if show_allowed else conflicts[conflicts["status"] == "Конфликт"]
    if query:
        c = c[c["resource"].astype(str).str.contains(query, case=False, na=False)]
    table = conflicts_table(c, sessions, anonymize)
    st.caption(f"Показано записей: {len(table)}")
    show_table(table)

    metrics = pd.DataFrame(
        [(k, v) for k, v in calc_metrics(sessions, conflicts).items() if k != "По типам"],
        columns=["Показатель", "Значение"])
    d1, d2, _ = st.columns([1, 1, 3])
    d1.download_button("⬇ Скачать CSV", to_csv_bytes(table), "conflicts.csv", "text/csv")
    d2.download_button(
        "⬇ Скачать XLSX",
        to_xlsx_bytes({"Конфликты": table, "Показатели": metrics}),
        "conflicts.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# --------------------------------------------------------------------------
# Страница 3. Загруженность
# --------------------------------------------------------------------------
def page_workload(bundle, sessions, conflicts):
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Тепловая карта", "Хронограмма", "Рейтинги", "Прогноз", "Сценарии", "Бэктест"])

    with tab1:
        what = st.radio("Показать", ["Число занятий", "Число конфликтов"], horizontal=True)
        if what == "Число занятий":
            show_chart(fig_heatmap(make_heatmap_table(sessions), "Занятия: день недели × время начала"))
        elif (conflicts["status"] == "Конфликт").any():
            show_chart(fig_heatmap(make_conflict_heatmap(conflicts), "Конфликты: день недели × время начала"))
        else:
            st.info("Конфликтов нет.")

    with tab2:
        kind = st.radio("Ресурс", ["Аудитория", "Преподаватель"], horizontal=True)
        col = "room_id" if kind == "Аудитория" else "teacher"
        c1, c2 = st.columns(2)
        resource = c1.selectbox(kind, sorted(sessions[col].unique()))
        semester = c2.selectbox("Семестр", sorted(sessions["semester"].unique()), key="tl_sem")
        if ((sessions[col] == resource) & (sessions["semester"] == semester)).any():
            show_chart(fig_timeline(sessions, col, resource, semester))
        else:
            st.info("В выбранном семестре у ресурса нет занятий.")

    with tab3:
        n = st.slider("Сколько позиций показывать", 5, 20, 10)
        left, right = st.columns(2)
        with left:
            rooms = bundle["room_load"].set_index("room_id")["load_percent"].head(n)
            show_chart(fig_top(rooms, "Загруженность аудиторий, %", "#4C78A8"))
            top = top_resources(conflicts, n)
            if len(top):
                show_chart(fig_top(top, "Ресурсы с наибольшим числом конфликтов"))
        with right:
            tl = bundle["teacher_load"]
            tl = tl[tl["Преподаватель"].isin(sessions["teacher"].unique())]
            st.markdown("**Мониторинг преподавателей** (по числу конфликтов и часам)")
            show_table(tl.head(n))


    with tab4:
        page_forecast(bundle)

    with tab5:
        page_scenarios(bundle)

    with tab6:
        page_full_backtest(bundle)


def page_forecast(bundle):
    """Сравнение ML-моделей и прогноз риска пересечения по каждому преподавателю."""
    st.markdown("### Прогноз риска пересечения у преподавателей")
    st.caption("Целевая переменная: наличие хотя бы одного временного пересечения занятий конкретного преподавателя в прогнозной неделе.")
    st.info("Если в системе ещё нет минимум 8 различных датированных недельных версий расписания, демонстрационное обучение выполняется на синтетических недельных сценариях. Такие метрики проверяют конвейер и не являются подтверждением точности на реальном расписании вуза.")

    left, right = st.columns([2, 1])
    with left:
        if st.button("Обучить и сравнить модели", type="primary"):
            try:
                with st.spinner("Формирование истории и временная проверка моделей..."):
                    history = build_training_data(bundle["sessions"], bundle.get("events"))
                    scores, best_name, best, train, test = train_compare(history)
                    bt = run_backtest(history)
                    st.session_state["forecast_history_source"] = str(history["history_source"].iloc[0])
                    st.session_state["forecast_model_scores"] = scores
                    st.session_state["forecast_backtest"] = bt
                    st.session_state["forecast_best_name"] = best_name
                st.success(f"Обучение завершено. Выбрана модель: {best_name}.")
            except Exception as exc:
                st.error(f"Не удалось обучить модели: {type(exc).__name__}: {exc}")

    with right:
        city = st.text_input("Город университета для погодного API", value="", placeholder="Например, Москва")
        if st.button("Получить прогноз погоды"):
            if not city.strip():
                st.warning("Укажите город университета. Геолокация пользователя не используется.")
            else:
                weather, source, status = fetch_weather(city.strip(), forecast_days=7)
                new_weather = persist_weather_incremental(weather)
                record_ingestion(source, "успешно" if not weather.empty else "ошибка/кэш",
                                 new_weather, payload_path=RAW / "weather_latest.json",
                                 detail=f"{status}; новых дневных записей: {new_weather}")
                st.session_state["forecast_weather"] = weather
                st.session_state["forecast_weather_status"] = status
                st.session_state["forecast_weather_city"] = city.strip()

    if "forecast_model_scores" in st.session_state:
        st.markdown("**Сравнение моделей на общей хронологической проверочной выборке (последние 25% недель).**")
        show_table(st.session_state["forecast_model_scores"].round(4))
        st.caption(f"Источник истории: {st.session_state.get('forecast_history_source', 'не определён')}. Лучшая модель выбирается по Brier score (качество вероятностей), затем по PR-AUC.")
        bt = st.session_state.get("forecast_backtest")
        if bt is not None and not bt.empty:
            st.markdown("**Бэктестирование со скользящим расширяющимся обучающим окном**")
            show_table(bt.groupby("Модель")[["F1", "PR-AUC", "Brier"]].mean().reset_index().round(4))
            st.download_button("Скачать подробный бэктест CSV", to_csv_bytes(bt), "backtest_results.csv", "text/csv")

    weather = st.session_state.get("forecast_weather")
    if weather is not None and not weather.empty:
        st.markdown(f"**Погодный контекст: {st.session_state.get('forecast_weather_city', '')}.**")
        show_table(weather)
        st.caption("Погодные данные доступны как внешний контекст. Они не включены в обучающие признаки модели, поскольку в демонстрационной истории не выявлена доказанная связь с пересечениями расписания; это предотвращает необоснованное влияние фактора на прогноз.")

    model_path = __import__("pathlib").Path(__file__).resolve().parent / "models" / "best_model.joblib"
    if model_path.exists():
        if st.button("Рассчитать прогноз по лучшей модели"):
            try:
                result, model_name = predict_next_week(bundle["sessions"], bundle.get("events"), weather,
                                                       st.session_state.get("forecast_weather_city", ""))
                st.session_state["forecast_result"] = result
                st.session_state["forecast_used_model"] = model_name
            except Exception as exc:
                st.error(f"Ошибка формирования прогноза: {type(exc).__name__}: {exc}")
        result = st.session_state.get("forecast_result")
        if result is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Преподавателей в прогнозе", len(result))
            c2.metric("Высокий риск", int((result["Уровень риска"] == "Высокий").sum()))
            c3.metric("Модель", st.session_state.get("forecast_used_model", "—"))
            show_table(result)
            st.caption("Границы 5–95% отражают разброс вероятностей деревьев Random Forest, а не гарантированный статистический доверительный интервал.")
            st.download_button("Скачать прогноз CSV", to_csv_bytes(result), "teacher_forecast.csv", "text/csv")
    else:
        st.caption("Сначала нажмите «Обучить и сравнить модели», затем рассчитайте прогноз.")


# --------------------------------------------------------------------------
# Страница 4. Рекомендации
# --------------------------------------------------------------------------
def page_recommendations(bundle, sessions, conflicts):
    real = conflicts[conflicts["status"] == "Конфликт"]
    if real.empty:
        st.success("Конфликтов нет, переносить нечего.")
        return

    def label(i):
        r = real.loc[i]
        return (f'{r["type"]} | {r["resource"]} | {r["semester"]}, {r["day"]} {r["time"]} | '
                f'{r["course_a"]} / {r["course_b"]}')

    choice = st.selectbox("Выберите конфликт", list(real.index), format_func=label)
    s, options = recommend(bundle["sessions"], real.loc[choice], bundle["events"])
    st.markdown(f'**Переносится занятие:** {s["course_code"]}-{s["section"]}, '
                f'{s["teacher"]}, {s["room_id"]}, {s["day"]} {s["start_time"]}-{s["end_time"]} '
                f'({s["semester"]})')
    if options.empty:
        st.warning("Подходящих вариантов в этот день нет.")
        return
    st.markdown("**Варианты переноса (по близости к исходному времени):**")
    show_table(options)
    st.download_button("⬇ Скачать варианты (CSV)", to_csv_bytes(options),
                       "recommendations.csv", "text/csv")


# --------------------------------------------------------------------------
# Страница 5. Мероприятия и погода
# --------------------------------------------------------------------------
def page_events(bundle, sessions, conflicts):
    events = bundle["events"]
    if events is None:
        st.info("Файл мероприятий не подключён. Подключите его в боковой панели "
                "и перезапустите анализ.")
    else:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("**Мероприятия университета** (повторяются еженедельно)")
            show_table(events[["event_id", "title", "type", "day", "start_time", "end_time",
                               "building", "room_id", "cancels_classes"]])
        with c2:
            show_chart(fig_events_by_day(events))
        ev_conf = conflicts[(conflicts["type"] == "Занятие и мероприятие")
                            & (conflicts["status"] == "Конфликт")]
        st.markdown(f"**Занятия, совпавшие с мероприятиями:** {len(ev_conf)}")
        if len(ev_conf):
            show_table(conflicts_table(ev_conf, sessions))
    st.divider()
    st.info("Погодный внешний фактор Open-Meteo загружается на вкладке «Прогноз» по указанному пользователем городу. "
            "Поскольку исходное расписание представлено недельными шаблонами без дат календаря, погода используется "
            "как контекстный источник и не связывается с конкретными занятиями без академического календаря.")


# --------------------------------------------------------------------------
# Страница 6. Качество данных и срезы
# --------------------------------------------------------------------------
def page_quality(bundle):
    st.markdown("**Отчёт о качестве данных**")
    dq = pd.DataFrame(list(bundle["dq_report"].items()), columns=["Проверка", "Строк"])
    left, right = st.columns([2, 3])
    with left:
        show_table(dq)
    with right:
        st.markdown(f'Текущий срез: **{bundle["snapshot_id"]}** '
                    f'({"создан" if bundle["snapshot_is_new"] else "данные не менялись, срез уже был сохранён"}).')
        st.markdown("**Журнал срезов аналитики**")
        show_table(list_snapshots())
        st.markdown("**Журнал внешних источников**")
        from pathlib import Path
        raw_dir = Path(__file__).resolve().parent / "data" / "raw"
        source_log = raw_dir / "source_ingestion_log.csv"
        if source_log.exists():
            show_table(pd.read_csv(source_log).tail(20))
        versions = raw_dir / "schedule_snapshots" / "schedule_versions.csv"
        if versions.exists():
            st.markdown("**История уникальных версий расписания**")
            show_table(pd.read_csv(versions))

    st.divider()
    st.markdown("**Сравнение двух срезов**")
    ids = list(list_snapshots()["snapshot_id"])
    if len(ids) < 2:
        st.info("Для сравнения нужно минимум два среза: запустите анализ для «Среза 1» "
                "и «Среза 2» из демо-данных (или для двух версий своего файла).")
        return
    c1, c2 = st.columns(2)
    old = c1.selectbox("Старый срез", ids, index=0)
    new = c2.selectbox("Новый срез", ids, index=len(ids) - 1)
    appeared, resolved, n_old, n_new = compare_snapshots(old, new)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Конфликтов в {old}", n_old)
    m2.metric("Устранено", len(resolved))
    m3.metric(f"Новых (в {new})", len(appeared))
    t1, t2 = st.tabs(["Новые конфликты", "Устранённые конфликты"])
    with t1:
        show_table(appeared)
    with t2:
        show_table(resolved)


def page_scenarios(bundle):
    """Вкладка «Сценарии»."""
    model_file = Path(__file__).resolve().parent / "models" / "best_model.joblib"
    if not model_file.exists():
        st.info("Сначала обучите модели на вкладке «Прогноз».")
        return
    name = st.selectbox("Готовый сценарий", list(PRESETS))
    text, preset = PRESETS[name]
    st.caption(text + " Ползунки можно менять, чтобы задать свой сценарий.")
    params = {}
    for key, col in zip(LIMITS, st.columns(3)):
        params[key] = col.slider(f"{LABELS[key]}, % (применимо до {int(LIMITS[key]*100)})", 0, 30,
                                 int(round(preset[key] * 100)), key=f"sc_{name}_{key}") / 100
    table, summary = run_scenario(bundle["sessions"], params)
    base = run_scenario(bundle["sessions"], PRESETS["Обычная неделя"][1])[1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Средний риск", f"{summary['Средний риск']:.1%}",
              f"{(summary['Средний риск'] - base['Средний риск'])*100:+.1f} п.п.", delta_color="inverse")
    c2.metric("Диапазон 5–95%", f"{summary['Нижняя граница']:.0%} – {summary['Верхняя граница']:.0%}")
    c3.metric("С высоким риском", summary["Преподавателей с высоким риском"])
    if summary["В пределах допустимых значений"] == "нет":
        st.warning("Значения выходят за область применимости: результат считать ненадёжным.")
    st.caption(f"Преподавателей с признаками вне диапазона обучения: {summary['Вне диапазона обучения, %']}%.")
    show_table(table.round(3))
    if st.button("Сравнить все готовые сценарии"):
        show_table(compare_presets(bundle["sessions"]).round(3))


def page_full_backtest(bundle):
    """Вкладка «Бэктест»: горизонты и остатки."""
    if st.button("Запустить полный бэктест (около 1–2 минут)"):
        with st.spinner("Идёт бэктест..."):
            history = build_training_data(bundle["sessions"], bundle.get("events"))
            st.session_state["full_bt"] = run_full_backtest(history)
    res = st.session_state.get("full_bt")
    if res is None:
        return
    st.markdown("**Ошибка (Brier) по горизонтам прогноза**")
    show_chart(px.line(res["by_horizon"], x="Горизонт, нед", y="Brier", color="Модель", markers=True))
    show_table(res["by_horizon"].round(4))
    st.markdown("**Остатки Random Forest (горизонт 1 неделя)**")
    show_table(pd.DataFrame([res["summary"]]).round(4))
    show_chart(px.bar(res["weekly"], x="week", y="resid", title="Средний остаток по неделям"))
    st.markdown("**Калибровка: прогноз и факт**")
    show_table(res["calibration"].round(3))
