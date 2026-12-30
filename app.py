"""NYC yellow taxi pickup explorer."""
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Yellow Cab | NYC", page_icon="🚕", layout="wide")
NY = ZoneInfo("America/New_York")
now = datetime.now(NY)
data = json.loads(Path(__file__).with_name("forecast.json").read_text(encoding="utf8"))
zones = data["zones"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data(ttl=600, show_spinner=False)
def weather():
    try:
        response = requests.get("https://api.weather.gov/stations/KNYC/observations/latest",
                                headers={"User-Agent": "NYCTaxiDemand (github.com/fulstackdeveloper/nyc-taxi-demand)"},
                                timeout=4)
        response.raise_for_status()
        p = response.json()["properties"]
        stamp = datetime.fromisoformat(p["timestamp"]).astimezone(NY)
        temp = p["temperature"]["value"]
        if temp is None or p["temperature"]["unitCode"] != "wmoUnit:degC":
            return None
        return stamp, temp, p["textDescription"]
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None


st.caption("NEW YORK CITY    /    YELLOW TAXIS")
st.title("Where are pickups busiest?")
st.write("Explore a typical week across 12 busy zones. The estimates use local time and historical trip patterns.")
st.caption(f"Trips from {data['first']} through {data['latest']}  ·  {data['trips']:,} pickups citywide and beyond  ·  Source: NYC TLC")
a, b, c = st.columns([2, 2, 3])
day = a.selectbox("Day of week", days, index=now.weekday())
hour = b.slider("Hour in New York", 0, 23, now.hour, format="%02d:00")
slot = days.index(day)*24 + hour
rank = pd.DataFrame([dict(Zone=z["name"], Pickups=z["forecast"][slot], lat=z["lat"], lon=z["lon"])
                     for z in zones]).sort_values("Pickups", ascending=False)
with c:
    obs = weather()
    if obs:
        stamp, temp, sky = obs
        label = "Latest" if datetime.now(NY)-stamp < timedelta(hours=2) else "Older"
        st.write(f"**Central Park  ·  {temp:.1f} °C  ·  {sky}**")
        st.caption(f"{label} NWS observation {stamp:%b %d, %H:%M %Z}. Context only, independent of the selected hour.")
    else:
        st.caption("Central Park weather unavailable. Pickup forecasts are available offline.")

overview, detail, evidence = st.tabs(["Pickup forecast", "Zone patterns", "Backtest"])
with overview:
    x, y, zcol = st.columns(3)
    x.metric("Estimated pickups across 12 zones", f"{rank.Pickups.sum():,}")
    y.metric("Busiest zone", rank.Zone.iloc[0])
    zcol.metric("Pickups in busiest zone", int(rank.Pickups.iloc[0]))
    left, right = st.columns([1.2, 1])
    chart = px.scatter_map(rank, lat="lat", lon="lon", size="Pickups", color="Pickups",
                           hover_name="Zone", hover_data={"lat":False, "lon":False},
                           size_max=38, zoom=9, center=dict(lat=40.744, lon=-73.89),
                           map_style="carto-positron", color_continuous_scale="YlOrRd")
    chart.update_layout(height=435, margin=dict(l=0,r=0,t=0,b=0), coloraxis_showscale=False)
    left.plotly_chart(chart, use_container_width=True)
    right.dataframe(rank[["Zone","Pickups"]], hide_index=True, use_container_width=True, height=456)
    st.caption("Markers represent approximate zone locations. Completed pickups reflect both rider demand and available taxis.")
    export = pd.DataFrame({z["name"]:z["forecast"] for z in zones})
    export.insert(0, "Hour", list(range(24))*7)
    export.insert(0, "Day", [d for d in days for _ in range(24)])
    st.download_button("Download weekly forecast", export.to_csv(index=False), "pickups.csv", "text/csv")
with detail:
    name = st.selectbox("Taxi zone", [z["name"] for z in zones])
    zone = next(z for z in zones if z["name"] == name)
    heat = px.imshow([zone["forecast"][i:i+24] for i in range(0,168,24)], y=days,
                     aspect="auto", labels=dict(x="Hour in New York", color="Pickups"),
                     color_continuous_scale="YlOrRd")
    heat.update_xaxes(dtick=1)
    st.plotly_chart(heat, use_container_width=True)
    st.subheader(f"Average hourly pickups in {data['latest']} · {name}")
    st.line_chart(pd.DataFrame({"Observed":zone["actual"], "Model":zone["predicted"]}),
                  x_label="Hour", y_label="Pickups")
    st.caption("These estimates were made with the earlier training window used in the backtest.")
with evidence:
    st.subheader("How well did the model predict a later month?")
    st.write(f"Training covered {data['first']} through {data['through']}. We skipped two months to approximate reporting delays, then evaluated {data['test_rows']:,} zone-hours in {data['latest']}.")
    st.write("The baseline averages the last four matching weekdays and hours in each zone. The model learns patterns across zones, days and hours using gradient boosting.")
    st.table(pd.DataFrame({"Model":data["model"],"Baseline":data["baseline"]}).rename(index={"mae":"Mean absolute error","rmse":"Root mean squared error","wape":"Weighted absolute percentage error (fraction)"}))
    st.write("Lower is better. The table below shows the average number of pickups missed per zone-hour.")
    st.dataframe(pd.DataFrame([{"Zone":z["name"],"Model MAE":z["mae"],"Baseline MAE":z["baseline"]} for z in zones]),hide_index=True,use_container_width=True)
    st.caption("The weekly view uses a separate fit on the latest three months. It excludes holidays, events and weather effects. No live trip feed is available here.")
st.markdown("[Trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Taxi zones](https://data.cityofnewyork.us/d/8meu-9t5y) · [Weather](https://api.weather.gov/stations/KNYC/observations/latest)")

