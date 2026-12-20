"""GUI: выгрузка результатов в CSV и XLSX, замена фамилий преподавателей идентификаторами."""
import io

import pandas as pd


def anonymize_teachers(conflicts, sessions):
    """Заменяет фамилии преподавателей на T001, T002... (одинаково во всех таблицах)."""
    names = sorted(sessions["teacher"].unique())
    mapping = {name: f"T{i:03d}" for i, name in enumerate(names, 1)}
    c = conflicts.copy()
    for col in ("teacher_a", "teacher_b"):
        c[col] = c[col].map(mapping)
    is_teacher = c["type"] == "Конфликт преподавателя"
    c.loc[is_teacher, "resource"] = c.loc[is_teacher, "resource"].map(mapping)
    return c


def to_csv_bytes(table):
    """CSV в кодировке UTF-8 с BOM, чтобы Excel правильно показал русские буквы."""
    return table.to_csv(index=False).encode("utf-8-sig")


def to_xlsx_bytes(sheets):
    """XLSX-файл: sheets - словарь {название листа: таблица}."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()
