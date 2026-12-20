"""Создаёт демонстрационные данные для GUI:
два среза расписания (demo_schedule.csv, demo_schedule_v2.csv) и файл мероприятий.
Старый generate_test_data.py и файл data/schedule.csv не затрагиваются."""
import random
import pandas as pd

random.seed(7)

SEMESTERS = ["Fall 2024", "Spring 2025", "Winter 2025", "Summer 2025"]
DEPARTMENTS = ["CS", "MATH", "PHYS", "CHEM"]
BUILDINGS = {"Anderson Hall": ["101", "102", "103", "201", "202", "203"],
             "Chemistry Complex": ["110", "120", "130", "210", "220", "230"],
             "Engineering Center": ["301", "302", "303", "310", "320", "330"]}
SURNAMES = ["Smith", "Brown", "Lee", "Garcia", "Miller", "Davis", "Wilson", "Moore",
            "Taylor", "Clark", "Hall", "Young", "King", "Wright", "Lopez", "Scott",
            "Green", "Baker", "Adams", "Nelson"]
TEACHERS = [f"{s} {i}." for s in SURNAMES for i in "AB"]
DAY_SETS = ["Mon,Wed,Fri", "Tue,Thu", "Mon,Wed", "Tue,Thu,Fri", "Fri"]
STARTS = ["08:00", "09:30", "11:00", "12:30", "14:00", "15:30", "17:00"]


def end_of(start, minutes=90):
    h, m = map(int, start.split(":"))
    total = h * 60 + m + minutes
    return f"{total // 60:02d}:{total % 60:02d}"


rows = []
for i in range(230):
    building = random.choice(list(BUILDINGS))
    start = random.choice(STARTS)
    capacity = random.choice([30, 40, 60, 80])
    dept = DEPARTMENTS[i % 4]
    rows.append({
        "course_code": f"{dept}{100 + i % 60}",
        "course_title": f"{dept} course {100 + i % 60}",
        "section_number": f"{1 + i % 3:03d}",
        "meeting_days": random.choice(DAY_SETS),
        "start_time": start,
        "end_time": end_of(start),
        "instructor": random.choice(TEACHERS),
        "building_name": building,
        "room": random.choice(BUILDINGS[building]),
        "room_capacity": capacity,
        "current_enrollment": int(capacity * random.uniform(0.3, 1.0)),
        "semester": random.choice(SEMESTERS),
    })
for r in random.sample(rows, 7):                       # превышение вместимости
    r["current_enrollment"] = r["room_capacity"] + random.randint(2, 10)

df = pd.DataFrame(rows)

lecture = df.iloc[0].copy()                            # поточная лекция
lecture["section_number"] = "002"
df = pd.concat([df, lecture.to_frame().T], ignore_index=True)

dirty = df.iloc[[5, 6, 7, 8]].copy()                   # «грязные» строки
dirty.iloc[0, df.columns.get_loc("room")] = "TBA"
dirty.iloc[1, df.columns.get_loc("instructor")] = "Staff"
dirty.iloc[2, df.columns.get_loc("end_time")] = "07:00"
dirty.iloc[3, df.columns.get_loc("start_time")] = None
df = pd.concat([df, dirty, df.iloc[[10, 11]]], ignore_index=True)
df.to_csv("data/demo_schedule.csv", index=False)

# Срез 2: часть занятий перенесена, часть удалена, добавлено несколько новых
v2 = df.copy()
for idx in random.sample(list(v2.index[:230]), 25):
    new_start = random.choice(STARTS)
    v2.loc[idx, "start_time"] = new_start
    v2.loc[idx, "end_time"] = end_of(new_start)
v2 = v2.drop(index=random.sample(list(v2.index[:230]), 6))
extra = v2.sample(5, random_state=3).copy()
extra["course_code"] = "MATH199"
extra["section_number"] = "009"
v2 = pd.concat([v2, extra], ignore_index=True)
v2.to_csv("data/demo_schedule_v2.csv", index=False)

# Мероприятия (повторяются еженедельно); пустая аудитория = весь корпус
events = []
titles = [("Chess club", "club"), ("Open day", "event"), ("Guest lecture", "lecture"),
          ("Robotics workshop", "workshop"), ("Career fair", "event"),
          ("Math olympiad", "competition"), ("Student council", "club"),
          ("Hackathon", "event"), ("Language cafe", "club"), ("Blood drive", "event")]
for k, (title, kind) in enumerate(titles, 1):
    building = random.choice(list(BUILDINGS))
    start = random.choice(STARTS)
    whole = title in ("Open day", "Career fair")
    events.append({
        "event_id": f"E{k:03d}", "title": title, "type": kind,
        "day": random.choice(["Mon", "Tue", "Wed", "Thu", "Fri"]),
        "start_time": start, "end_time": end_of(start, random.choice([60, 90, 120])),
        "building_name": building,
        "room": "" if whole else random.choice(BUILDINGS[building]),
        "cancels_classes": "yes" if whole else "no",
    })
pd.DataFrame(events).to_csv("data/demo_events.csv", index=False)
print("Созданы: data/demo_schedule.csv, data/demo_schedule_v2.csv, data/demo_events.csv")
