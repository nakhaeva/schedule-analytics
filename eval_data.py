"""Тестовый набор с заранее внесёнными пересечениями.

Сначала строится расписание без единого конфликта, затем в него вносятся известные
пересечения, допустимые совпадения, «ловушки» (случаи, которые конфликтом не являются)
и строки с ошибками. Список внесённого (truth) нужен для расчёта полноты и точности."""
import random

import pandas as pd

SEMESTERS = ["Fall 2024", "Winter 2025", "Spring 2025", "Summer 2025"]
BUILDINGS = {"Anderson Hall": ["101", "102", "103", "201", "202", "203"],
             "Chemistry Complex": ["110", "120", "130", "210", "220", "230"],
             "Engineering Center": ["301", "302", "303", "310", "320", "330"]}
STARTS = ["08:00", "09:30", "11:00", "12:30", "14:00", "15:30", "17:00"]
DAY_SETS = [["Mon", "Wed", "Fri"], ["Tue", "Thu"], ["Mon", "Wed"], ["Tue", "Thu", "Fri"], ["Fri"]]
DAYS5 = ["Mon", "Tue", "Wed", "Thu", "Fri"]
TYPES = ["Конфликт преподавателя", "Конфликт аудитории", "Превышение вместимости",
         "Занятие и мероприятие"]


def t2m(s):
    h, m = map(int, s.split(":"))
    return h * 60 + m


def m2t(m):
    return f"{m // 60:02d}:{m % 60:02d}"


def norm_section(x):
    """Секции '001' и 1 считаются одинаковыми (CSV читается с потерей нулей)."""
    x = str(x)
    return str(int(x)) if x.isdigit() else x


class Schedule:
    """Расписание, в которое занятия добавляются только если не создают конфликтов."""

    def __init__(self, seed, n_teachers=30, room_mult=1):
        self.rnd = random.Random(seed)
        self.rows = []
        self.busy = {}          # (kind, ресурс, семестр, день) -> [(начало, конец, id)]
        self.teachers = [f"Teacher{i:02d} {c}." for i in range(n_teachers) for c in "A"]
        self.rooms = [(b, r if k == 0 else f"{r}-{k}") for k in range(room_mult)
                      for b, rs in BUILDINGS.items() for r in rs]
        self.events = []        # мероприятия: день, корпус, аудитория ('' = весь корпус), время

    def overlapping(self, kind, res, sem, day, s, e):
        return {i for (a, b, i) in self.busy.get((kind, res, sem, day), []) if a < e and s < b}

    def add(self, code, section, sem, days, s, e, teacher, building, room, cap, enr):
        sid = (code, norm_section(section))
        for d in days:
            self.busy.setdefault(("T", teacher, sem, d), []).append((s, e, sid))
            self.busy.setdefault(("R", f"{building} {room}", sem, d), []).append((s, e, sid))
        self.rows.append({
            "course_code": code, "course_title": f"Course {code}", "section_number": section,
            "meeting_days": ",".join(days), "start_time": m2t(s), "end_time": m2t(e),
            "instructor": teacher, "building_name": building, "room": room,
            "room_capacity": cap, "current_enrollment": enr, "semester": sem})
        return sid

    def event_hit(self, day, building, room, s, e):
        """True, если в это время в этой аудитории (или во всём корпусе) идёт мероприятие."""
        return any(ev["day"] == day and ev["building_name"] == building
                   and ev["room"] in ("", room) and t2m(ev["start_time"]) < e and s < t2m(ev["end_time"])
                   for ev in self.events)

    def free(self, sem, days, s, e, teacher, building, room):
        return all(not self.overlapping("T", teacher, sem, d, s, e)
                   and not self.overlapping("R", f"{building} {room}", sem, d, s, e) for d in days)

    def make_base(self, n):
        """Расписание без конфликтов: n занятий, каждое с уникальным кодом курса."""
        made, tries = 0, 0
        while made < n and tries < n * 200:
            tries += 1
            sem, days = self.rnd.choice(SEMESTERS), self.rnd.choice(DAY_SETS)
            s = t2m(self.rnd.choice(STARTS))
            teacher = self.rnd.choice(self.teachers)
            building, room = self.rnd.choice(self.rooms)
            if (self.free(sem, days, s, s + 90, teacher, building, room)
                    and not any(self.event_hit(d, building, room, s, s + 90) for d in days)):
                cap = self.rnd.choice([30, 40, 60, 80])
                self.add(f"B{made:04d}", "001", sem, days, s, s + 90, teacher, building, room,
                         cap, int(cap * self.rnd.uniform(0.3, 1.0)))
                made += 1
        return made


def make_events(sch, n=8):
    """Мероприятия (еженедельные); каждое четвёртое занимает весь корпус."""
    for k in range(n):
        building, room = sch.rnd.choice(sch.rooms)
        start = t2m(sch.rnd.choice(STARTS))
        whole = k % 4 == 3
        sch.events.append({"event_id": f"E{k + 1:03d}", "title": f"Event {k + 1}", "type": "event",
                           "day": sch.rnd.choice(DAYS5), "start_time": m2t(start),
                           "end_time": m2t(start + 120), "building_name": building,
                           "room": "" if whole else room, "cancels_classes": "yes" if whole else "no"})
    return sch.events


def build_dataset(seed=11, n_base=220, n_each=12):
    """Возвращает (расписание, мероприятия, truth, число внесённых ошибок данных)."""
    sch = Schedule(seed)
    events = make_events(sch)
    sch.make_base(n_base)
    base = [dict(r) for r in sch.rows]
    used, truth, ctr = set(), [], [0]

    def new_code():
        ctr[0] += 1
        return f"X{ctr[0]:04d}"

    def pick_base(multi=True):
        pool = [r for r in base if r["course_code"] not in used]
        sch.rnd.shuffle(pool)
        for r in pool:
            used.add(r["course_code"])
            return r
        raise RuntimeError("не хватило базовых занятий")

    def pair(typ, a_code, a_sec, b_code, b_sec, sem, day):
        truth.append({"type": typ, "sem": sem, "day": day,
                      "ids": frozenset({(a_code, norm_section(a_sec)), (b_code, norm_section(b_sec))})})

    # 1. конфликты преподавателя: то же время (сдвиг 30 мин), тот же преподаватель, другая аудитория
    done = 0
    while done < n_each:
        a = pick_base(); day = sch.rnd.choice(a["meeting_days"].split(","))
        s = t2m(a["start_time"]) + 30; e = s + 90
        sid_a = (a["course_code"], norm_section(a["section_number"]))
        for building, room in sch.rnd.sample(sch.rooms, len(sch.rooms)):
            if (sch.overlapping("T", a["instructor"], a["semester"], day, s, e) == {sid_a}
                    and not sch.overlapping("R", f"{building} {room}", a["semester"], day, s, e)
                    and not sch.event_hit(day, building, room, s, e)):
                code = new_code()
                sch.add(code, "001", a["semester"], [day], s, e, a["instructor"], building, room, 60, 30)
                pair("Конфликт преподавателя", a["course_code"], "001", code, "001", a["semester"], day)
                done += 1
                break

    # 2. конфликты аудитории: та же аудитория и время, другой преподаватель
    done = 0
    while done < n_each:
        a = pick_base(); day = sch.rnd.choice(a["meeting_days"].split(","))
        s = t2m(a["start_time"]) + 30; e = s + 90
        sid_a = (a["course_code"], norm_section(a["section_number"]))
        res = f'{a["building_name"]} {a["room"]}'
        if (sch.overlapping("R", res, a["semester"], day, s, e) != {sid_a}
                or sch.event_hit(day, a["building_name"], a["room"], s, e)):
            continue
        for teacher in sch.rnd.sample(sch.teachers, len(sch.teachers)):
            if not sch.overlapping("T", teacher, a["semester"], day, s, e):
                code = new_code()
                sch.add(code, "001", a["semester"], [day], s, e, teacher, a["building_name"],
                        a["room"], a["room_capacity"], 10)
                pair("Конфликт аудитории", a["course_code"], "001", code, "001", a["semester"], day)
                done += 1
                break

    # 3. превышение вместимости
    for _ in range(n_each):
        a = pick_base()
        for r in sch.rows:
            if r["course_code"] == a["course_code"]:
                r["current_enrollment"] = int(r["room_capacity"]) + sch.rnd.randint(1, 15)
        for d in a["meeting_days"].split(","):
            truth.append({"type": "Превышение вместимости", "sem": a["semester"], "day": d,
                          "ids": frozenset({(a["course_code"], norm_section(a["section_number"]))})})

    # 4. занятие и мероприятие (аудитория мероприятия или любая аудитория корпуса)
    done = 0
    while done < min(n_each, 2 * len(events)):
        ev = sch.rnd.choice(events); sem = sch.rnd.choice(SEMESTERS)
        s = t2m(ev["start_time"]) + 30; e = s + 90
        building = ev["building_name"]
        room = ev["room"] or sch.rnd.choice(BUILDINGS[building])
        teacher = sch.rnd.choice(sch.teachers)
        if sch.free(sem, [ev["day"]], s, e, teacher, building, room):
            code = new_code()
            sch.add(code, "001", sem, [ev["day"]], s, e, teacher, building, room, 60, 30)
            truth.append({"type": "Занятие и мероприятие", "sem": sem, "day": ev["day"],
                          "ids": frozenset({(code, "1")})})
            done += 1

    # 5. допустимые совпадения: поточные лекции (тот же курс, преподаватель, аудитория, время)
    streams = []
    for _ in range(n_each // 2):
        a = pick_base(); day = a["meeting_days"].split(",")[0]
        s, e = t2m(a["start_time"]), t2m(a["end_time"])
        sch.add(a["course_code"], "002", a["semester"], [day], s, e, a["instructor"],
                a["building_name"], a["room"], a["room_capacity"], 10)
        streams.append(frozenset({(a["course_code"], "1"), (a["course_code"], "2")}))

    # 6. «ловушки»: на конфликт похожи, но конфликтом не являются
    negatives = 0
    for _ in range(n_each):
        a = pick_base(); day = a["meeting_days"].split(",")[0]
        sem = a["semester"]; s = t2m(a["end_time"]); e = s + 90
        if (sch.free(sem, [day], s, e, a["instructor"], a["building_name"], a["room"])
                and not sch.event_hit(day, a["building_name"], a["room"], s, e)):         # встык
            sch.add(new_code(), "001", sem, [day], s, e, a["instructor"], a["building_name"],
                    a["room"], a["room_capacity"], 10)
            negatives += 1
        other_b = [b for b in BUILDINGS if b != a["building_name"]][0]                    # другой корпус
        s2, e2 = t2m(a["start_time"]), t2m(a["end_time"])
        t = sch.rnd.choice(sch.teachers)
        if (sch.free(sem, [day], s2, e2, t, other_b, a["room"])
                and not sch.event_hit(day, other_b, a["room"], s2, e2)):
            sch.add(new_code(), "001", sem, [day], s2, e2, t, other_b, a["room"], 60, 30)
            negatives += 1
        other_sem = [x for x in SEMESTERS if x != sem][0]                                  # другой семестр
        if sch.free(other_sem, [day], s2, e2, a["instructor"], a["building_name"], a["room"]):   # event-free: слот a свободен от мероприятий
            sch.add(new_code(), "001", other_sem, [day], s2, e2, a["instructor"],
                    a["building_name"], a["room"], a["room_capacity"], 10)
            negatives += 1

    df = pd.DataFrame(sch.rows)
    # 7. строки с ошибками данных (известное число каждого вида)
    dirty = df.iloc[[3, 4, 5, 6]].copy().reset_index(drop=True)
    dirty.loc[0, "room"] = "TBA"
    dirty.loc[1, "instructor"] = "Staff"
    dirty.loc[2, "end_time"] = "07:00"
    dirty.loc[3, "start_time"] = None
    df = pd.concat([df, dirty, df.iloc[[10, 11]]], ignore_index=True)
    info = {"пропуски": 1, "дубликаты": 2, "служебные": 2, "время": 1,
            "потоки": len(streams), "ловушки": negatives}
    return df, pd.DataFrame(events), truth, streams, info
