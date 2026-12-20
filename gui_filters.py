"""GUI: общие фильтры панели (срез данных уже выбран при запуске анализа)."""
import streamlit as st


def sidebar_filters(bundle, run_id):
    """Рисует фильтры в боковой панели и возвращает выбранные значения.
    Пустой выбор означает «без ограничения»."""
    sessions, conflicts = bundle["sessions"], bundle["conflicts"]
    st.sidebar.subheader("Фильтры")
    return {
        "semester": st.sidebar.multiselect(
            "Семестр (период)", sorted(sessions["semester"].unique()), key=f"f_sem_{run_id}"),
        "type": st.sidebar.multiselect(
            "Тип конфликта", sorted(conflicts["type"].unique()), key=f"f_type_{run_id}"),
        "building": st.sidebar.multiselect(
            "Корпус", sorted(sessions["building"].unique()), key=f"f_bld_{run_id}"),
        "department": st.sidebar.multiselect(
            "Подразделение", sorted(sessions["department"].dropna().unique()),
            key=f"f_dep_{run_id}"),
        "severity": st.sidebar.multiselect(
            "Критичность", sorted(conflicts["severity"].unique()), key=f"f_sev_{run_id}"),
    }


def apply_filters(bundle, sel):
    """Применяет выбранные фильтры к занятиям и конфликтам."""
    s, c = bundle["sessions"], bundle["conflicts"]
    if sel["semester"]:
        s = s[s["semester"].isin(sel["semester"])]
        c = c[c["semester"].isin(sel["semester"])]
    if sel["building"]:
        s = s[s["building"].isin(sel["building"])]
        c = c[c["building"].isin(sel["building"])]
    if sel["department"]:
        s = s[s["department"].isin(sel["department"])]
        c = c[c["department"].isin(sel["department"])]
    if sel["type"]:
        c = c[c["type"].isin(sel["type"])]
    if sel["severity"]:
        c = c[c["severity"].isin(sel["severity"])]
    return s, c
