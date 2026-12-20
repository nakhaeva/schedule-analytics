"""Разнородные источники: CSV расписания, HTTP mock API мероприятий, Open-Meteo API."""
from __future__ import annotations
import json, os, threading, time, hashlib, csv
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
RAW = BASE / 'data' / 'raw'
EVENTS_FILE = BASE / 'data' / 'mock_events.json'

class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if urlparse(self.path).path != '/api/events':
            self.send_error(404); return
        try:
            payload = EVENTS_FILE.read_bytes()
            self.send_response(200); self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(payload))); self.end_headers(); self.wfile.write(payload)
        except Exception as exc:
            self.send_error(500, str(exc))
    def log_message(self, *_): pass

_server = None
_server_lock = threading.Lock()
def ensure_mock_api(port=8765):
    global _server
    with _server_lock:
        if _server is not None: return f'http://127.0.0.1:{port}/api/events'
        try:
            _server = ThreadingHTTPServer(('127.0.0.1', port), _Handler)
        except OSError:
            # Another Streamlit rerun/process may already own the port.
            return f'http://127.0.0.1:{port}/api/events'
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{port}/api/events'

def _get(url, params=None, timeout=12, attempts=3):
    last = None
    for n in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=timeout); r.raise_for_status(); return r
        except requests.RequestException as exc:
            last = exc; time.sleep(0.5 * (n + 1))
    raise RuntimeError(f'Источник недоступен: {url}: {last}')

def fetch_events():
    RAW.mkdir(parents=True, exist_ok=True)
    url = ensure_mock_api()
    try:
        payload = _get(url).json()
        (RAW / 'events_latest.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        return pd.DataFrame(payload.get('events', [])), 'mock_api', 'успешно'
    except Exception as exc:
        cache = RAW / 'events_latest.json'
        if cache.exists():
            data = json.loads(cache.read_text(encoding='utf-8'))
            return pd.DataFrame(data.get('events', [])), 'mock_api_cache', f'кэш: {exc}'
        return pd.DataFrame(), 'mock_api', f'ошибка: {exc}'

def fetch_weather(city='', forecast_days=7):
    """Получает прогноз Open-Meteo. Город задаётся пользователем; ключ API не нужен."""
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        if not str(city).strip():
            raise ValueError('Укажите город университета для получения погоды')
        geo = _get('https://geocoding-api.open-meteo.com/v1/search', {'name': city, 'count': 1, 'language': 'ru', 'format': 'json'}).json()
        results = geo.get('results') or []
        if not results: raise ValueError(f'Город не найден: {city}')
        place = results[0]; lat, lon = place['latitude'], place['longitude']
        data = _get('https://api.open-meteo.com/v1/forecast', {
            'latitude': lat, 'longitude': lon, 'daily': 'temperature_2m_mean,precipitation_sum,precipitation_probability_max,weather_code',
            'forecast_days': min(max(int(forecast_days), 1), 16), 'timezone': 'auto'
        }).json()
        daily = data.get('daily', {})
        frame = pd.DataFrame({'date': daily.get('time', []), 'temperature_mean': daily.get('temperature_2m_mean', []),
                              'precipitation_mm': daily.get('precipitation_sum', []),
                              'precipitation_probability': daily.get('precipitation_probability_max', []),
                              'weather_code': daily.get('weather_code', [])})
        (RAW / 'weather_latest.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        frame['city'] = place.get('name', city)
        return frame, 'open_meteo_api', 'успешно'
    except Exception as exc:
        cache = RAW / 'weather_latest.json'
        if cache.exists():
            data = json.loads(cache.read_text(encoding='utf-8')); d = data.get('daily', {})
            frame = pd.DataFrame({'date': d.get('time', []), 'temperature_mean': d.get('temperature_2m_mean', []),
                                  'precipitation_mm': d.get('precipitation_sum', []),
                                  'precipitation_probability': d.get('precipitation_probability_max', []),
                                  'weather_code': d.get('weather_code', [])})
            frame['city'] = city
            return frame, 'open_meteo_cache', f'кэш: {exc}'
        return pd.DataFrame(), 'open_meteo_api', f'ошибка: {exc}'


def record_ingestion(source, status, records=0, payload_path=None, detail=''):
    """Append-only журнал попыток загрузки; одинаковые данные идентифицируются checksum."""
    RAW.mkdir(parents=True, exist_ok=True)
    checksum=''
    if payload_path and Path(payload_path).exists(): checksum=hashlib.sha256(Path(payload_path).read_bytes()).hexdigest()
    log=RAW/'source_ingestion_log.csv'; exists=log.exists()
    with log.open('a',newline='',encoding='utf-8') as f:
        w=csv.writer(f);
        if not exists: w.writerow(['timestamp','source','status','records','checksum','detail'])
        w.writerow([datetime.now().isoformat(timespec='seconds'),source,status,records,checksum,detail])


def save_schedule_version(frame, source_name='schedule'):
    """Сохраняет новую версию расписания один раз; индекс служит историей для обучения."""
    import pandas as pd
    root=RAW/'schedule_snapshots'; root.mkdir(parents=True,exist_ok=True)
    # Контрольная сумма содержимого нормализованной таблицы обеспечивает идемпотентность.
    payload=frame.to_csv(index=False).encode('utf-8'); checksum=hashlib.sha256(payload).hexdigest()
    index=root/'schedule_versions.csv'
    columns=['version_id','captured_at','week_key','checksum','source','rows','path']
    log=pd.read_csv(index) if index.exists() else pd.DataFrame(columns=columns)
    for col in columns:
        if col not in log.columns: log[col] = ''
    now = datetime.now()
    week_key = pd.Timestamp(now).to_period('W').start_time.date().isoformat()
    same_week = log[(log['week_key'].astype(str) == week_key) &
                    (log['checksum'].astype(str) == checksum)]
    if not same_week.empty:
        return same_week.iloc[0]['version_id'], False
    version_id=f'V{len(log)+1:04d}'; filename=f'{version_id}_{checksum[:10]}.csv'
    (root/filename).write_bytes(payload)
    row=pd.DataFrame([[version_id,now.isoformat(timespec='seconds'),week_key,checksum,source_name,len(frame),filename]],columns=columns)
    pd.concat([log,row],ignore_index=True).to_csv(index,index=False)
    return version_id, True


def persist_events_incremental(events: pd.DataFrame):
    """Дописывает только новые версии событий; повторный импорт не дублирует строки."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / 'events_history.csv'
    if events is None or events.empty:
        return 0
    frame = events.copy()
    frame['_row_hash'] = frame.astype(str).agg('|'.join, axis=1).map(
        lambda value: hashlib.sha256(value.encode('utf-8')).hexdigest())
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=list(frame.columns))
    known = set(old.get('_row_hash', pd.Series(dtype=str)).astype(str))
    new = frame[~frame['_row_hash'].isin(known)].copy()
    if not new.empty:
        pd.concat([old, new.astype(str)], ignore_index=True).to_csv(path, index=False, encoding='utf-8')
    return len(new)


def persist_weather_incremental(weather: pd.DataFrame):
    """Накопление уникальных дневных погодных значений (повторные ответы не дублируются)."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / 'weather_history.csv'
    if weather is None or weather.empty:
        return 0
    frame = weather.copy()
    frame['_row_hash'] = frame.astype(str).agg('|'.join, axis=1).map(
        lambda value: hashlib.sha256(value.encode('utf-8')).hexdigest())
    old = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=list(frame.columns))
    known = set(old.get('_row_hash', pd.Series(dtype=str)).astype(str))
    new = frame[~frame['_row_hash'].isin(known)].copy()
    if not new.empty:
        pd.concat([old, new.astype(str)], ignore_index=True).to_csv(path, index=False, encoding='utf-8')
    return len(new)
