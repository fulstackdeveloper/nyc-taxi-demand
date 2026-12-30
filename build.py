"""Build the compact forecast used by the public dashboard."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from source import aggregate, RAW

MAP_URL = "https://data.cityofnewyork.us/resource/8meu-9t5y.geojson?$limit=500"


def zones():
    path = RAW / "map.json"
    if not path.exists():
        response = requests.get(MAP_URL, timeout=90)
        response.raise_for_status()
        path.write_bytes(response.content)
    result = {}
    for f in json.loads(path.read_bytes())["features"]:
        p = f["properties"]
        ring = max(f["geometry"]["coordinates"], key=lambda x: len(x[0]))[0]
        lon, lat = np.mean(ring, axis=0)[:2]
        result[int(p["locationid"])] = dict(name=p["zone"], lat=round(lat, 5), lon=round(lon, 5))
    return result


def grid(counts, ids, first, last):
    times = pd.date_range(first, last, freq="h", inclusive="left")
    idx = pd.MultiIndex.from_product([times, ids], names=["time", "zone"])
    df = counts.set_index(["time", "zone"]).rides.reindex(idx, fill_value=0).reset_index()
    df["day"] = df.time.dt.dayofweek
    df["hour"] = df.time.dt.hour
    return df


def features(frame):
    return frame[["zone", "day", "hour"]]


def fit(frame):
    return HistGradientBoostingRegressor(
        loss="poisson", categorical_features=[True, True, False],
        max_iter=140, max_leaf_nodes=48, learning_rate=.1,
        early_stopping=False, random_state=42
    ).fit(features(frame), frame.rides)


def benchmark(train, test):
    keys = ["zone", "day", "hour"]
    profile = train.tail(28 * 24 * train.zone.nunique()).groupby(keys).rides.mean()
    return test.join(profile.rename("baseline"), on=keys).baseline.to_numpy()


def errors(y, pred):
    diff = np.asarray(pred) - np.asarray(y)
    return dict(mae=round(float(np.abs(diff).mean()), 2),
                rmse=round(float(np.sqrt(np.mean(diff**2))), 2),
                wape=round(float(np.abs(diff).sum()/np.sum(y)), 4))


def build(end):
    months = pd.period_range(end=end, periods=6, freq="M")
    with ThreadPoolExecutor(3) as pool:
        counts = pd.concat(pool.map(aggregate, months), ignore_index=True)
    geo = zones()
    cutoff = months[3].start_time
    past = counts[(counts.time < cutoff) & counts.zone.isin(geo)]
    ids = past.groupby("zone").rides.sum().nlargest(12).index.tolist()
    train = grid(counts, ids, months[0].start_time, cutoff)
    test = grid(counts, ids, end.start_time, (end+1).start_time)
    test["model"] = fit(train).predict(features(test))
    test["baseline"] = benchmark(train, test)
    # The deployed profile uses the latest three months after evaluation.
    recent = grid(counts, ids, cutoff, (end+1).start_time)
    monday = pd.Timestamp("2024-01-01")
    week = grid(counts, ids, monday, monday + pd.Timedelta(days=7))
    week["estimate"] = fit(recent).predict(features(week))
    report = dict(first=str(months[0]), through=str(months[2]), latest=str(end),
                  trips=int(counts.rides.sum()), test_rows=len(test), zones=[],
                  model=errors(test.rides, test.model), baseline=errors(test.rides, test.baseline))
    for z in ids:
        t = test[test.zone == z]
        report["zones"].append(dict(id=z, **geo[z],
            forecast=week.loc[week.zone == z, "estimate"].round().astype(int).tolist(),
            actual=t.groupby("hour").rides.mean().round(1).tolist(),
            predicted=t.groupby("hour").model.mean().round(1).tolist(),
            mae=errors(t.rides, t.model)["mae"], baseline=errors(t.rides, t.baseline)["mae"]))
    Path("forecast.json").write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    print({k:v for k,v in report.items() if k != "zones"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default="2026-10")
    with threadpool_limits(limits=1):
        build(pd.Period(parser.parse_args().end, freq="M"))

