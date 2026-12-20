"""GUI: построение интерактивных графиков Plotly."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import DAYS

COLORS = {"Конфликт": "#E45756", "Без конфликта": "#4C78A8"}


def fig_count_by(conflicts, column, title, order=None, color="#4C78A8"):
    """Столбчатая диаграмма: число конфликтов по значениям столбца."""
    real = conflicts[conflicts["status"] == "Конфликт"]
    counts = real[column].value_counts()
    if order is not None:
        counts = counts.reindex(order, fill_value=0)
    fig = px.bar(x=counts.index.astype(str), y=counts.values, title=title,
                 labels={"x": "", "y": "Число конфликтов"})
    fig.update_traces(marker_color=color)
    return fig


def fig_severity(conflicts):
    """Кольцевая диаграмма: доли конфликтов по критичности."""
    real = conflicts[conflicts["status"] == "Конфликт"]
    counts = real["severity"].value_counts()
    return px.pie(names=counts.index, values=counts.values, hole=0.5,
                  title="Критичность конфликтов")


def make_conflict_heatmap(conflicts):
    """Таблица «день недели x час начала» по числу конфликтов."""
    real = conflicts[conflicts["status"] == "Конфликт"].copy()
    real["hour"] = real["start"].str[:2].astype(int)
    table = real.pivot_table(index="day", columns="hour", values="type",
                             aggfunc="count", fill_value=0)
    return table.reindex(DAYS, fill_value=0)


def fig_heatmap(table, title):
    """Тепловая карта по таблице «день недели x час начала»."""
    t = table.copy()
    t.columns = [f"{int(h):02d}:00" for h in t.columns]
    return px.imshow(t, text_auto=True, aspect="auto", title=title,
                     color_continuous_scale="YlOrRd",
                     labels={"x": "Время начала", "y": "День недели", "color": "Количество"})


def fig_timeline(sessions, resource_col, resource, semester):
    """Хронограмма занятости ресурса (аудитории или преподавателя) за неделю."""
    d = sessions[(sessions[resource_col] == resource)
                 & (sessions["semester"] == semester)].copy()
    base = pd.Timestamp("2000-01-03")
    d["Начало"] = base + pd.to_timedelta(d["start_min"], unit="m")
    d["Конец"] = base + pd.to_timedelta(d["end_min"], unit="m")
    d["Статус"] = d["in_conflict"].map({1: "Конфликт", 0: "Без конфликта"})
    d["Занятие"] = d["course_code"] + "-" + d["section"].astype(str)
    fig = px.timeline(d, x_start="Начало", x_end="Конец", y="day", color="Статус",
                      text="Занятие", color_discrete_map=COLORS,
                      category_orders={"day": DAYS},
                      hover_data=["teacher", "room_id", "start_time", "end_time"],
                      title=f"{resource}, {semester}")
    fig.update_yaxes(autorange="reversed", title="")
    fig.update_xaxes(tickformat="%H:%M", title="Время")
    fig.update_layout(barmode="overlay")
    fig.update_traces(opacity=0.75)
    return fig


def fig_top(series, title, color="#E45756"):
    """Горизонтальная диаграмма рейтинга (значения по убыванию сверху вниз)."""
    fig = px.bar(x=series.values, y=series.index.astype(str), orientation="h",
                 title=title, labels={"x": "Значение", "y": ""})
    fig.update_traces(marker_color=color)
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_events_by_day(events):
    """Число мероприятий по дням недели."""
    counts = events["day"].value_counts().reindex(DAYS, fill_value=0)
    fig = px.bar(x=counts.index, y=counts.values, title="Мероприятия по дням недели",
                 labels={"x": "", "y": "Число мероприятий"})
    fig.update_traces(marker_color="#72B7B2")
    return fig


def fig_conflict_forecast(series, next_label, forecast):
    """Конфликты по семестрам (факт) и прогноз на следующий семестр (пунктир)."""
    fig = go.Figure()
    fig.add_scatter(x=list(series.index), y=list(series.values), mode="lines+markers",
                    name="Факт", line=dict(color="#4C78A8"))
    fig.add_scatter(x=[series.index[-1], next_label], y=[series.values[-1], forecast],
                    mode="lines+markers", name="Прогноз",
                    line=dict(color="#E45756", dash="dash"))
    fig.update_layout(title="Число конфликтов по семестрам и прогноз",
                      yaxis_title="Число конфликтов")
    return fig
