"""Главный файл GUI. Запуск:  streamlit run app.py"""
import streamlit as st

from gui_filters import sidebar_filters, apply_filters
from gui_pages import (PAGES, render_data_controls, page_overview, page_conflicts,
                       page_workload, page_recommendations, page_events, page_quality)

st.set_page_config(page_title="Мониторинг расписания преподавателей", layout="wide")
st.session_state.setdefault("bundle", None)
st.session_state.setdefault("run_id", 0)

st.title("Мониторинг расписания преподавателей")
st.sidebar.title("Навигация")
page = st.sidebar.radio("Страница", PAGES, label_visibility="collapsed")
render_data_controls()

bundle = st.session_state["bundle"]
if bundle is None:
    st.info("Выберите источник данных в боковой панели и нажмите «Запустить анализ».")
    st.stop()

selected = sidebar_filters(bundle, st.session_state["run_id"])
sessions, conflicts = apply_filters(bundle, selected)
st.caption(f'Источник: {bundle["source_name"]} · срез {bundle["snapshot_id"]}')

if page != "Качество данных и срезы" and sessions.empty:
    st.warning("При выбранных фильтрах нет данных. Измените фильтры.")
    st.stop()

if page == "Обзор":
    page_overview(sessions, conflicts)
elif page == "Перечень конфликтов":
    page_conflicts(sessions, conflicts)
elif page == "Загруженность":
    page_workload(bundle, sessions, conflicts)
elif page == "Рекомендации":
    page_recommendations(bundle, sessions, conflicts)
elif page == "Мероприятия и погода":
    page_events(bundle, sessions, conflicts)
else:
    page_quality(bundle)
