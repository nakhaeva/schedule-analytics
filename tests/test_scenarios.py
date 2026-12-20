import pandas as pd
from scenarios import apply_scenario


def _sessions():
    return pd.DataFrame({'teacher': ['A', 'B'] * 10, 'start_min': [540] * 20, 'end_min': [630] * 20})


def test_empty_scenario_changes_nothing():
    d = apply_scenario(_sessions())
    assert d[['teacher', 'start_min', 'end_min']].equals(_sessions())


def test_extra_classes_are_added_with_same_length():
    d = apply_scenario(_sessions(), extra=0.1)
    assert len(d) == 22 and ((d.end_min - d.start_min) == 90).all()
