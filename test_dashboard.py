import json
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import requests
from streamlit.testing.v1 import AppTest
from build import benchmark, grid


def test_week():
    d = json.loads(Path("forecast.json").read_text())
    assert len({z["id"] for z in d["zones"]}) == 12
    assert d["test_rows"] == 12*24*pd.Period(d["latest"]).days_in_month
    for zone in d["zones"]:
        assert len(zone["forecast"]) == 168
        assert min(zone["forecast"]) >= 0
        assert len(zone["actual"]) == len(zone["predicted"]) == 24


def test_baseline_excludes_earlier_weeks_and_other_zones():
    rows = pd.DataFrame(dict(time=pd.date_range("2026-01-05", periods=5, freq="7D"),
                             zone=1, rides=[1000, 2, 4, 6, 8]))
    train = grid(rows, [1,2], "2026-01-05", "2026-02-09")
    test = grid(rows, [1,2], "2026-02-09", "2026-02-10")
    assert benchmark(train, test)[:3].tolist() == [5,0,0]


def test_controls_without_weather():
    with patch("requests.get", side_effect=requests.Timeout):
        app = AppTest.from_file("app.py", default_timeout=60).run()
        assert not app.exception
        app.selectbox[0].select("Sunday")
        app.slider[0].set_value(23)
        app.selectbox[1].select(app.selectbox[1].options[-1])
        app.run()
        assert not app.exception
        d = json.loads(Path("forecast.json").read_text())
        assert app.metric[0].value == f"{sum(z['forecast'][167] for z in d['zones']):,}"

