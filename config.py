"""Настройки проекта: пути, названия столбцов и справочники."""

DATA_FILE = "data/schedule.csv"   # исходный файл расписания
OUTPUT_DIR = "output"             # сюда сохраняются графики и файлы для DataLens

# Названия столбцов в исходном CSV -> внутренние названия.
# Если в вашем файле столбцы называются иначе, меняется только эта таблица.
RENAME = {
    "course_code": "course_code",
    "course_title": "course_title",
    "section_number": "section",
    "meeting_days": "days",
    "start_time": "start_time",
    "end_time": "end_time",
    "instructor": "teacher",
    "building_name": "building",
    "room": "room",
    "room_capacity": "capacity",
    "current_enrollment": "enrolled",
    "semester": "semester",
}

# Поля, без которых занятие нельзя проанализировать
REQUIRED = ["course_code", "section", "days", "start_time", "end_time",
            "teacher", "building", "room", "semester"]

# Служебные значения, которые не являются настоящими аудиториями и преподавателями
SERVICE_VALUES = ["tba", "online", "staff", "n/a", "-"]

# Дни недели в порядке следования
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]

# Учебный день (в минутах от полуночи): 08:00 - 20:00
DAY_START = 8 * 60
DAY_END = 20 * 60
