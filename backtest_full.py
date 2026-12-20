"""Полный бэктест: скользящее начало прогноза, горизонты 1-4 недели, диагностика остатков."""
import pandas as pd
from forecasting import FEATURES, OUTPUT, _models, _metrics

def horizon_backtest(history, horizons=(1, 2, 3, 4), first=26, step=2):
    """Для горизонта h признаки известны на начало прогноза, цель - через h недель."""
    weeks = sorted(history['week_index'].unique())
    rows, preds = [], []
    for h in horizons:
        d = history.sort_values(['teacher', 'week_index']).copy()
        d['y'] = d.groupby('teacher')['target'].shift(-(h - 1))
        d = d.dropna(subset=['y'])
        d['y'] = d['y'].astype(int)
        for origin in weeks[first::step]:
            train = d[d['week_index'] + h - 1 < origin]   # только известные к началу прогноза цели
            test = d[d['week_index'] == origin]
            if test.empty or train['y'].nunique() < 2 or test['y'].nunique() < 2:
                continue
            for name, model in _models().items():
                model.fit(train[FEATURES], train['y'])
                p = model.predict_proba(test[FEATURES])[:, 1]
                rows.append({'Модель': name, 'Горизонт, нед': h, 'Начало прогноза': int(origin), **_metrics(test['y'], p)})
                preds.append(pd.DataFrame({'Модель': name, 'h': h, 'week': int(origin), 'teacher': test['teacher'].to_numpy(),
                                           'y': test['y'].to_numpy(), 'p': p}))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)

def residual_diagnostics(preds, model):
    r = preds[(preds['Модель'] == model) & (preds['h'] == 1)].copy()
    r['resid'] = r['y'] - r['p']
    weekly = r.groupby('week')['resid'].mean()
    bins = pd.cut(r['p'], [0, .2, .4, .6, .8, 1], include_lowest=True)
    calibration = r.groupby(bins, observed=True).agg(n=('y', 'size'), predicted=('p', 'mean'), actual=('y', 'mean')).reset_index()
    calibration['p'] = calibration['p'].astype(str)
    summary = {'Среднее остатков': r['resid'].mean(), 'СКО остатков': r['resid'].std(),
               'Автокорреляция недельных остатков (лаг 1)': weekly.autocorr(1),
               'Доля крупных ошибок (|остаток| > 0,5)': (r['resid'].abs() > .5).mean()}
    teachers = r.groupby('teacher')['resid'].apply(lambda x: x.abs().mean()).sort_values(ascending=False).head(5).reset_index()
    return summary, weekly.reset_index(), calibration, teachers

def run_full_backtest(history):
    metrics, preds = horizon_backtest(history)
    by_h = metrics.groupby(['Модель', 'Горизонт, нед'])[['F1', 'PR-AUC', 'Brier']].mean().reset_index()
    best = by_h[by_h['Горизонт, нед'] == 1].sort_values('Brier').iloc[0]['Модель']
    summary, weekly, calibration, teachers = residual_diagnostics(preds, 'Random Forest')
    OUTPUT.mkdir(exist_ok=True)
    for name, frame in (('backtest_full', metrics), ('backtest_by_horizon', by_h), ('residuals_weekly', weekly),
                        ('residuals_calibration', calibration), ('residuals_teachers', teachers),
                        ('residuals_summary', pd.DataFrame([summary]))):
        frame.to_csv(OUTPUT / f'{name}.csv', index=False, encoding='utf-8-sig')
    return {'by_horizon': by_h, 'best_h1': best, 'summary': summary, 'weekly': weekly,
            'calibration': calibration, 'teachers': teachers}
