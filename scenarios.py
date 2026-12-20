"""Сценарное моделирование: внешние обстоятельства меняют расписание, модель пересчитывает риск.

Погода и мероприятия не входят в признаки модели, поэтому сценарии задаются тем,
как внешние события сказываются на расписании."""
import numpy as np
import pandas as pd
from forecasting import STRUCT, _teacher_features, _current_teacher_overlap_set, predict_next_week, DATA

# Диапазоны, в пределах которых результат считается применимым (доли занятий).
LIMITS = {'substitutions': 0.10, 'extra': 0.15, 'moved': 0.20}
LABELS = {'substitutions': 'Замены преподавателей', 'extra': 'Дополнительные занятия',
          'moved': 'Переносы по времени'}
PRESETS = {
    'Обычная неделя': ('Расписание не меняется.', {'substitutions': 0, 'extra': 0, 'moved': 0}),
    'Сезон ОРВИ': ('Часть преподавателей болеет, их занятия передаются коллегам.', {'substitutions': .08, 'extra': 0, 'moved': .03}),
    'Отработки после праздников': ('Пропущенные занятия добавляются в сетку.', {'substitutions': 0, 'extra': .10, 'moved': .03}),
    'Крупное мероприятие': ('Аудитории заняты, часть занятий переносится на другое время.', {'substitutions': 0, 'extra': 0, 'moved': .15}),
}

def apply_scenario(sessions, substitutions=0, extra=0, moved=0, seed=0):
    rng = np.random.default_rng(seed)
    d = sessions.reset_index(drop=True).copy()
    pick = lambda share: rng.choice(len(d), int(round(share * len(d))), replace=False)
    teachers = d['teacher'].unique()
    for i in pick(substitutions):
        d.loc[i, 'teacher'] = rng.choice(teachers)
    for i in pick(moved):
        length = d.at[i, 'end_min'] - d.at[i, 'start_min']
        start = int(np.clip(d.at[i, 'start_min'] + rng.choice([-90, -60, 60, 90]), 480, 1200 - length))
        d.loc[i, ['start_min', 'end_min']] = [start, start + length]
    added = d.iloc[pick(extra)].copy()
    if len(added):
        length = added['end_min'] - added['start_min']
        start = rng.integers(16, 35, len(added)) * 30
        added['start_min'] = start
        added['end_min'] = start + length.to_numpy()
        d = pd.concat([d, added], ignore_index=True)
    d['in_conflict'] = 0
    return d

def outside_training_range(sessions):
    """Доля преподавателей, у которых признаки сценария выходят за пределы обучающей истории."""
    hist = pd.read_csv(DATA / 'forecast_training_history.csv')
    rows = pd.DataFrame([_teacher_features(g) for _, g in sessions.groupby('teacher')])
    bad = ((rows[STRUCT] < hist[STRUCT].min()) | (rows[STRUCT] > hist[STRUCT].max())).any(axis=1)
    return float(bad.mean())

def run_scenario(sessions, params, runs=10, seed=2026):
    """Среднее по нескольким случайным реализациям сценария."""
    results, outside = [], []
    n = 1 if not any(params.values()) else runs
    for k in range(n):
        d = apply_scenario(sessions, **params, seed=seed + k)
        out, _ = predict_next_week(d, save=False)
        results.append(out[['Преподаватель', 'Вероятность конфликта', 'Нижняя граница', 'Верхняя граница']])
        outside.append(outside_training_range(d))
    table = pd.concat(results).groupby('Преподаватель', as_index=False).mean()
    applicable = all(params[k] <= LIMITS[k] + 1e-9 for k in LIMITS)
    summary = {'Средний риск': table['Вероятность конфликта'].mean(),
               'Нижняя граница': table['Нижняя граница'].mean(),
               'Верхняя граница': table['Верхняя граница'].mean(),
               'Преподавателей с высоким риском': int((table['Вероятность конфликта'] > .6).sum()),
               'Вне диапазона обучения, %': round(100 * float(np.mean(outside)), 1),
               'В пределах допустимых значений': 'да' if applicable else 'нет'}
    return table.sort_values('Вероятность конфликта', ascending=False), summary

def compare_presets(sessions):
    rows = [{'Сценарий': name, **run_scenario(sessions, params)[1]} for name, (_, params) in PRESETS.items()]
    return pd.DataFrame(rows)
