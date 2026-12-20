"""Формирование временных обучающих наблюдений, сравнение моделей и прогноз."""
from __future__ import annotations
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss, average_precision_score
from sklearn.inspection import permutation_importance
import joblib

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / 'models'; OUTPUT = BASE / 'output'; DATA = BASE / 'data'
FEATURES = ['sessions_count','active_days','total_hours','max_daily_sessions','mean_daily_hours','min_gap_minutes','unique_rooms','target_lag_1','target_rolling_4w','week_sin','week_cos']
EDA_FEATURES = FEATURES + ['event_count','rain_mm','temperature_mean']

STRUCT = ['sessions_count','active_days','total_hours','max_daily_sessions','mean_daily_hours','min_gap_minutes','unique_rooms']

def _teacher_features(g):
    """Недельные характеристики преподавателя. Семестры не смешиваются друг с другом."""
    n = g['semester'].nunique()
    day = g.groupby(['semester','day'])
    hours = (g['end_min']-g['start_min']).groupby([g['semester'],g['day']]).sum()/60
    gaps = []
    for _, tg in day:
        x = tg.sort_values('start_min')
        if len(x) > 1: gaps.extend((x['start_min'].iloc[1:].to_numpy()-x['end_min'].iloc[:-1].to_numpy()).tolist())
    return {'sessions_count': len(g)/n, 'active_days': day.ngroups/n,
            'total_hours': float(hours.sum())/n, 'max_daily_sessions': int(day.size().max()),
            'mean_daily_hours': float(hours.mean()), 'min_gap_minutes': float(min(gaps)) if gaps else 240.0,
            'unique_rooms': int(g['room_id'].nunique())}

class LastValueNaive:
    """Базовое решение: на следующей неделе будет то же, что на предыдущей."""
    def fit(self, X, y): return self
    def predict_proba(self, X):
        p = X['target_lag_1'].fillna(0).to_numpy(float)
        return np.column_stack([1-p, p])

def _make_week_schedule(base, rng):
    d = base.copy()
    # Моделируем реалистичные изменения недельной версии расписания.
    for i in d.index:
        if rng.random() < 0.075:
            start = int(d.at[i, 'start_min']) + int(rng.choice([-120,-90,-60,60,90,120]))
            start = int(np.clip(round(start/30)*30, 8*60, 17*60))
            duration = int(d.at[i, 'end_min'] - d.at[i, 'start_min'])
            d.at[i, 'start_min'] = start; d.at[i, 'end_min'] = min(start+duration, 20*60)
        if rng.random() < 0.018:
            d.at[i, 'teacher'] = str(rng.choice(base['teacher'].unique()))
    return d

def _weekly_rows(schedule, events, weather, week_index, rng, perturb=True):
    d = _make_week_schedule(schedule, rng) if perturb else schedule.copy()
    # label: наличие хотя бы одной фактической временной коллизии преподавателя за неделю
    overlap_ids = set()
    for (_, day), g in d.groupby(['semester','day']):
        for teacher, tg in g.groupby('teacher'):
            rows = tg.sort_values('start_min').to_dict('records')
            for i in range(len(rows)):
                for j in range(i+1, len(rows)):
                    if rows[j]['start_min'] < rows[i]['end_min']:
                        overlap_ids.add(teacher)
    if perturb:
        event_count = max(0, int((len(events) if events is not None else 0) + rng.integers(-3, 4)))
        rain = float(rng.gamma(1.6, 2.0)); temp = float(10 + 12*np.sin(2*np.pi*(week_index%52)/52) + rng.normal(0,3))
    else:
        event_count = int(len(events)) if events is not None else 0
        rain = np.nan; temp = np.nan
    result=[]
    for teacher, g in d.groupby('teacher'):
        row={'teacher':teacher,'week_index':week_index,'week_start':(pd.Timestamp('2025-01-06')+pd.Timedelta(weeks=week_index)).date().isoformat(),
             **_teacher_features(g),'event_count':event_count,'rain_mm':rain,'temperature_mean':temp,
             'week_sin':np.sin(2*np.pi*week_index/52),'week_cos':np.cos(2*np.pi*week_index/52),'target':int(teacher in overlap_ids)}
        result.append(row)
    return result

def build_training_data(sessions, events=None, weeks=52, seed=2026):
    """Исторический ряд синтетических недельных версий на основе демо-расписания.

    Это экспериментальный набор для проверки методики, а не реальные архивные факты вуза.
    Для промышленного прогноза его нужно заменить архивом фактических версий расписания.
    """
    base=sessions.copy()
    if 'start_min' not in base: raise ValueError('В расписании отсутствуют start_min/end_min')
    if 'room_id' not in base: base['room_id']=base['building'].astype(str)+' '+base['room'].astype(str)
    rng=np.random.default_rng(seed); rows=[]
    # Если накоплено не менее 8 реально датированных недельных версий, используем их.
    versions_index=DATA/'raw'/'schedule_snapshots'/'schedule_versions.csv'
    if versions_index.exists():
        versions=pd.read_csv(versions_index)
        if len(versions)>=8:
            versions['captured_at']=pd.to_datetime(versions['captured_at'],errors='coerce')
            versions=versions.dropna(subset=['captured_at']).sort_values('captured_at')
            versions['week_key']=versions['captured_at'].dt.to_period('W').astype(str)
            versions=versions.drop_duplicates('week_key',keep='last')
            if len(versions)>=8:
                for w,(_,v) in enumerate(versions.iterrows()):
                    snap=pd.read_csv(versions_index.parent/v['path'])
                    rows.extend(_weekly_rows(snap,events,None,w,rng,perturb=False))
                result=pd.DataFrame(rows).sort_values('week_index').reset_index(drop=True)
                date_map={i:ts.date().isoformat() for i,ts in enumerate(versions['captured_at'])}
                result['week_start']=result['week_index'].map(date_map)
                result['history_source']='actual_schedule_versions'
                result = _add_lag_features(result)
                return result
    # Иначе демонстрируем полный цикл на синтетических недельных изменениях; источник помечен явно.
    for w in range(weeks): rows.extend(_weekly_rows(base, events, None, w, rng))
    result=pd.DataFrame(rows).sort_values('week_index').reset_index(drop=True)
    result['history_source']='synthetic_scenarios'
    result = _add_lag_features(result)
    return result

def _add_lag_features(history):
    """Лаги рассчитываются только по предыдущим неделям конкретного преподавателя."""
    history=history.sort_values(['teacher','week_index']).copy()
    grouped=history.groupby('teacher',sort=False)
    history['target_lag_1']=grouped['target'].shift(1)
    history['target_rolling_4w']=grouped['target'].transform(lambda x: x.shift(1).rolling(4,min_periods=1).mean())
    # Без утечки: характеристики расписания берутся из ПРЕДЫДУЩЕЙ недели, а не из прогнозируемой.
    history[STRUCT]=grouped[STRUCT].shift(1)
    return history.dropna(subset=['target_lag_1']).sort_values(['week_index','teacher']).reset_index(drop=True)

def _models(seed=42):
    return {
      'Базовая (наивный прогноз)': LastValueNaive(),
      'Логистическая регрессия': Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=seed))]),
      'Random Forest': Pipeline([('imputer',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=250,min_samples_leaf=3,class_weight=None,random_state=seed))]),
      'Градиентный бустинг': Pipeline([('imputer',SimpleImputer(strategy='median')),('model',HistGradientBoostingClassifier(max_iter=150,learning_rate=.07,l2_regularization=1.0,random_state=seed))]),
    }

def _metrics(y, p, threshold=.5):
    pred=(p>=threshold).astype(int)
    return {'Accuracy':accuracy_score(y,pred),'Precision':precision_score(y,pred,zero_division=0),
            'Recall':recall_score(y,pred,zero_division=0),'F1':f1_score(y,pred,zero_division=0),
            'ROC-AUC':roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
            'PR-AUC':average_precision_score(y,p) if len(np.unique(y))>1 else np.nan,
            'Brier':brier_score_loss(y,p)}

def train_compare(history):
    if len(history['week_index'].unique()) < 8: raise ValueError('Для временной проверки требуется не менее 8 недель')
    weeks=sorted(history.week_index.unique()); cut=max(1,int(len(weeks)*.75)); train=history[history.week_index.isin(weeks[:cut])]; test=history[history.week_index.isin(weeks[cut:])]
    if train.target.nunique()<2 or test.target.nunique()<2: raise ValueError('В обучающей и тестовой выборках должны присутствовать оба класса. Увеличьте объём исторических данных.')
    Xtr=train[FEATURES]; ytr=train.target; Xte=test[FEATURES]; yte=test.target
    results=[]; fitted={}
    for name,model in _models().items():
        model.fit(Xtr,ytr); p=model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else model.decision_function(Xte)
        if p.min()<0 or p.max()>1: p=(p-p.min())/(p.max()-p.min()+1e-9)
        m=_metrics(yte,p); m['Модель']=name; results.append(m); fitted[name]=model
    scores=pd.DataFrame(results).sort_values(['Brier','PR-AUC'],ascending=[True,False]).reset_index(drop=True)
    best_name=scores.iloc[0]['Модель']; best=fitted[best_name]
    MODEL_DIR.mkdir(exist_ok=True); joblib.dump({'model':best,'features':FEATURES,'name':best_name},MODEL_DIR/'best_model.joblib')
    scores.to_csv(OUTPUT/'model_comparison.csv',index=False)
    history.to_csv(DATA/'forecast_training_history.csv',index=False)
    exploratory_analysis(history)
    return scores,best_name,best,train,test

def _current_teacher_overlap_set(sessions):
    conflicted=set()
    for (_,day,teacher),g in sessions.groupby(['semester','day','teacher']):
        x=g.sort_values('start_min')
        starts=x['start_min'].to_numpy(); ends=x['end_min'].to_numpy()
        if any(starts[j] < ends[i] for i in range(len(x)) for j in range(i+1,len(x))):
            conflicted.add(teacher)
    return conflicted

def predict_next_week(sessions, events=None, weather=None, city='', save=True):
    model_path=MODEL_DIR/'best_model.joblib'
    if not model_path.exists(): raise FileNotFoundError('Сначала обучите модели на странице «Прогноз»')
    artifact=joblib.load(model_path); model=artifact['model']
    rows=[]
    rain=float(weather['precipitation_mm'].mean()) if weather is not None and not weather.empty else np.nan
    temp=float(weather['temperature_mean'].mean()) if weather is not None and not weather.empty else np.nan
    event_count=len(events) if events is not None else 0
    for teacher,g in sessions.groupby('teacher'):
        rows.append({'teacher':teacher,**_teacher_features(g),'week_sin':np.sin(2*np.pi*0/52),'week_cos':1.0,
          'actual_conflict_sessions':int(g['in_conflict'].sum()) if 'in_conflict' in g.columns else 0})
    frame=pd.DataFrame(rows)
    history_path=DATA/'forecast_training_history.csv'
    if history_path.exists():
        hist=pd.read_csv(history_path).sort_values(['teacher','week_index'])
        synthetic = 'history_source' in hist.columns and hist['history_source'].astype(str).eq('synthetic_scenarios').any()
        current_conflicted = _current_teacher_overlap_set(sessions)
        lag_rows=[]
        for _, current in frame.iterrows():
            teacher=current['teacher']; h=hist[hist.teacher==teacher].sort_values('week_index')
            if synthetic:
                current_label=float(teacher in current_conflicted)
                lag_rows.append({'target_lag_1':current_label,'target_rolling_4w':current_label})
            else:
                lag_rows.append({'target_lag_1':float(h.target.iloc[-1]) if len(h) else np.nan,
                                 'target_rolling_4w':float(h.target.tail(4).mean()) if len(h) else np.nan})
        lag_frame=pd.DataFrame(lag_rows)
        for col in lag_frame.columns: frame[col]=lag_frame[col].values
    else:
        frame['target_lag_1']=np.nan; frame['target_rolling_4w']=np.nan
    X=frame[FEATURES]
    p=model.predict_proba(X)[:,1]
    # Интервалы разброса ансамбля деревьев для Random Forest; для иных моделей — приближённая полоса.
    fitted=model.named_steps.get('model') if hasattr(model,'named_steps') else model
    if hasattr(fitted, 'estimators_'):
        Xt=model.named_steps['imputer'].transform(X)
        tree_p=np.vstack([tree.predict_proba(Xt)[:,1] for tree in fitted.estimators_])
        lo=np.minimum(np.quantile(tree_p,0.05,axis=0),p); hi=np.maximum(np.quantile(tree_p,0.95,axis=0),p)
    else:
        spread=np.sqrt(np.maximum(p*(1-p),0)/max(len(frame),1))
        lo=np.maximum(0,p-1.645*spread); hi=np.minimum(1,p+1.645*spread)
    out=pd.DataFrame({'Преподаватель':frame.teacher,'Вероятность конфликта':p,'Нижняя граница':lo,'Верхняя граница':hi,
                      'Уровень риска':pd.cut(p,[-.001,.3,.6,1.001],labels=['Низкий','Средний','Высокий']).astype(str),
                      'Занятий в расписании':frame.sessions_count,'Дней с занятиями':frame.active_days,
                      'Фактически конфликтных занятий':frame.actual_conflict_sessions,'Модель':artifact['name'],'Дата прогноза':pd.Timestamp.now().date().isoformat()})
    out=out.sort_values('Вероятность конфликта',ascending=False)
    if save:
        OUTPUT.mkdir(exist_ok=True); out.to_csv(OUTPUT/'forecast_by_teacher.csv',index=False); out.to_csv(OUTPUT/'datalens_teacher_forecast.csv',index=False)
    return out,artifact['name']

def run_backtest(history):
    """Expanding-window backtest: train on past weeks, test on next block."""
    weeks=sorted(history.week_index.unique()); rows=[]
    for i in range(max(4,int(len(weeks)*.5)),len(weeks)-2,4):
        tr=history[history.week_index.isin(weeks[:i])]; te=history[history.week_index.isin(weeks[i:i+4])]
        if tr.target.nunique()<2 or te.target.nunique()<2: continue
        for name,model in _models().items():
            model.fit(tr[FEATURES],tr.target); p=model.predict_proba(te[FEATURES])[:,1]
            m=_metrics(te.target,p); rows.append({'Модель':name,'Начало тестового окна':int(weeks[i]),**m})
    result=pd.DataFrame(rows); result.to_csv(OUTPUT/'backtest_results.csv',index=False); return result


def exploratory_analysis(history):
    """Минимальный воспроизводимый EDA для отчёта и DataLens."""
    OUTPUT.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
    desc=history[EDA_FEATURES+['target']].describe().T.reset_index().rename(columns={'index':'feature'})
    desc.to_csv(OUTPUT/'eda_descriptive_statistics.csv',index=False)
    history.groupby('week_index',as_index=False).agg(teachers=('teacher','nunique'),conflict_rate=('target','mean')).to_csv(OUTPUT/'eda_weekly_dynamics.csv',index=False)
    history[EDA_FEATURES+['target']].corr(numeric_only=True).to_csv(OUTPUT/'eda_correlation_matrix.csv')
    history.groupby('target').size().rename('observations').reset_index().to_csv(OUTPUT/'eda_class_balance.csv',index=False)
    return desc
