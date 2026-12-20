"""Модуль обработки данных: загрузка, очистка, нормализация, разворачивание дней."""
import pandas as pd

from config import RENAME, REQUIRED, SERVICE_VALUES, DAYS


def load_data(path):
    """Читает CSV-файл и приводит названия столбцов к внутренним."""
    df = pd.read_csv(path, dtype=str)    # всё как текст: номера аудиторий и секций не должны стать числами
    df = df.rename(columns=RENAME)
    return df


def time_to_minutes(series):
    """Переводит время вида '09:00' в число минут от полуночи."""
    s = series.astype(str).str.strip()
    t = pd.to_datetime(s, format="%H:%M", errors="coerce")
    # если время записано как '9:00 AM', пробуем второй формат
    t = t.fillna(pd.to_datetime(s, format="%I:%M %p", errors="coerce"))
    return t.dt.hour * 60 + t.dt.minute


def minutes_to_str(minutes):
    """Переводит минуты от полуночи обратно в строку 'ЧЧ:ММ'."""
    minutes = int(minutes)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def clean_data(df):
    """Удаляет пропуски, дубликаты, служебные значения и неверное время.

    Возвращает очищенную таблицу и словарь с отчётом о качестве данных.
    """
    report = {"Загружено строк": len(df)}

    # убираем лишние пробелы в текстовых полях
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # 1. пропуски в обязательных полях
    before = len(df)
    df = df.dropna(subset=REQUIRED)
    report["Удалено строк с пропусками"] = before - len(df)

    # 2. дубликаты
    before = len(df)
    df = df.drop_duplicates()
    report["Удалено дубликатов"] = before - len(df)

    # 3. служебные значения вместо аудитории или преподавателя
    before = len(df)
    is_service = (df["room"].str.lower().isin(SERVICE_VALUES)
                  | df["teacher"].str.lower().isin(SERVICE_VALUES))
    df = df[~is_service]
    report["Удалено со служебными значениями (TBA, Online)"] = before - len(df)

    # 4. некорректное время: не распознано или окончание не позже начала
    before = len(df)
    df = df.copy()
    df["start_min"] = time_to_minutes(df["start_time"])
    df["end_min"] = time_to_minutes(df["end_time"])
    bad_time = (df["start_min"].isna() | df["end_min"].isna()
                | (df["end_min"] <= df["start_min"]))
    df = df[~bad_time]
    report["Удалено с неверным временем"] = before - len(df)

    report["Осталось строк"] = len(df)
    return df.reset_index(drop=True), report


def normalize_data(df):
    """Приводит преподавателей, аудитории и числовые поля к единому виду."""
    df = df.copy()
    df["teacher"] = df["teacher"].str.split().str.join(" ").str.title()
    df["building"] = df["building"].str.split().str.join(" ").str.title()
    df["room"] = df["room"].str.upper().str.replace(" ", "", regex=False)
    # одинаковые номера аудиторий в разных корпусах - разные аудитории
    df["room_id"] = df["building"] + " " + df["room"]
    df["capacity"] = pd.to_numeric(df["capacity"], errors="coerce")
    df["enrolled"] = pd.to_numeric(df["enrolled"], errors="coerce")
    return df


def expand_days(df):
    """Превращает 'Mon,Wed,Fri' в три строки: по одной на каждый день."""
    df = df.copy()
    df["day"] = df["days"].str.split(",")
    df = df.explode("day")
    df["day"] = df["day"].str.strip().str[:3].str.title()
    df = df[df["day"].isin(DAYS)]
    df = df.reset_index(drop=True)
    df["session_id"] = df.index + 1      # номер занятия в конкретный день
    return df


def prepare_data(path):
    """Полная подготовка данных: загрузка -> очистка -> нормализация -> дни."""
    df = load_data(path)
    df, report = clean_data(df)
    df = normalize_data(df)
    df = expand_days(df)
    return df, report
