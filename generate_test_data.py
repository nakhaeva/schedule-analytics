"""Создаёт тестовый файл расписания data/schedule.csv (если нет настоящего датасета)."""
import random
import pandas as pd

random.seed(42)

SEMESTERS = ["Fall 2024", "Spring 2025", "Winter 2025", "Summer 2025"]
BUILDINGS = {"Anderson Hall": ["101", "102", "103", "201", "202", "203"],
             "Chemistry Complex": ["110", "120", "130", "210", "220", "230"],
             "Engineering Center": ["301", "302", "303", "310", "320", "330"]}
TEACHERS = [f"{n} {c}." for n in ["Smith", "Brown", "Lee", "Garcia", "Miller", "Davis",
            "Wilson", "Moore", "Taylor", "Clark", "Hall", "Young", "King", "Wright",
            "Lopez", "Scott", "Green", "Baker", "Adams", "Nelson"] for c in "AB"]
DAY_SETS = ["Mon,Wed,Fri", "Tue,Thu", "Mon,Wed", "Tue,Thu,Fri", "Fri"]
STARTS = ["08:00", "09:30", "11:00", "12:30", "14:00", "15:30", "17:00"]

rows = []
for i in range(200):
    building = random.choice(list(BUILDINGS))
    start = random.choice(STARTS)
    h, m = map(int, start.split(":"))
    end_min = h * 60 + m + 90
    capacity = random.choice([30, 40, 60, 80])
    rows.append({
        "course_code": f"CS{100 + i % 70}",
        "course_title": f"Course {100 + i % 70}",
        "section_number": f"{1 + i % 3:03d}",
        "meeting_days": random.choice(DAY_SETS),
        "start_time": start,
        "end_time": f"{end_min // 60:02d}:{end_min % 60:02d}",
        "instructor": random.choice(TEACHERS),
        "building_name": building,
        "room": random.choice(BUILDINGS[building]),
        "room_capacity": capacity,
        "current_enrollment": int(capacity * random.uniform(0.3, 1.0)),
        "semester": random.choice(SEMESTERS),
    })

# несколько занятий с превышением вместимости
for r in random.sample(rows, 6):
    r["current_enrollment"] = r["room_capacity"] + random.randint(2, 10)

df = pd.DataFrame(rows)

# поточная лекция: два одинаковых занятия подряд (допустимое совпадение)
lecture = df.iloc[0].copy()
lecture["section_number"] = "002"
df = pd.concat([df, lecture.to_frame().T], ignore_index=True)

# "грязные" данные для проверки очистки
dirty = df.iloc[[5, 6, 7, 8]].copy()
dirty.iloc[0, df.columns.get_loc("room")] = "TBA"
dirty.iloc[1, df.columns.get_loc("instructor")] = "Staff"
dirty.iloc[2, df.columns.get_loc("end_time")] = "07:00"
dirty.iloc[3, df.columns.get_loc("start_time")] = None
df = pd.concat([df, dirty, df.iloc[[10, 11]]], ignore_index=True)   # + 2 дубликата

df.to_csv("data/schedule.csv", index=False)
print("Создан data/schedule.csv, строк:", len(df))
