# NYC taxi demand forecasting

Which New York taxi zones see the most yellow cab pickups at 8 a.m. on a Monday? Choose a New York weekday and hour, compare 12 busy zones on the map, inspect each zone's weekly pattern, and download all 168 hours as CSV.

The app uses completed pickups as a proxy for demand. Taxi availability also affects these counts. The live panel shows the latest Central Park weather observation, with its timestamp. It does not alter the estimates.

## October 2026 backtest

Across 8,928 zone-hours, gradient boosting reduced mean absolute error by **29.7%** relative to a four-week seasonal average. At JFK Airport, the average miss fell from 40.11 to 33.89 pickups per hour.

| Metric | Gradient boosting | Seasonal average |
| --- | ---: | ---: |
| Mean absolute error (pickups per zone-hour) | 30.10 | 42.83 |
| Root mean squared error | 46.82 | 67.13 |
| Sum of absolute errors / total pickups | 16.10% | 22.92% |

This result covers one month. The dashboard reads the current rolling evaluation from [forecast.json](forecast.json). The table above records the original experiment.

## Run the app

Use Python 3.11 in a virtual environment.

```bash
python -m venv .venv
# PowerShell
.venv\Scripts\Activate.ps1
# Linux or macOS
# source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The snapshot ships with the app. No API keys or training downloads are needed to start. Online map tiles and the weather panel require network access. Rankings and charts use local data.

## Reproduce the experiment

```bash
python -m pip install -r requirements-dev.txt
python build.py --end 2026-10
python -m pytest -q
```

1. [source.py](source.py) reads pickup timestamps and zone IDs from six monthly [NYC TLC yellow taxi files](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) using HTTP byte ranges. It filters timestamps outside each file's month, then caches hourly counts under raw/. The initial window includes 23,036,898 pickups before zone selection. Use a fresh cache to pick up upstream corrections.
2. [build.py](build.py) selects the 12 busiest mapped zones using May–July alone. It fills missing zone-hours with zeros and trains a scikit-learn histogram gradient boosting regressor with Poisson loss. Inputs are zone, weekday and hour. Clocks use local wall time, so the repeated fall hour is combined and a missing spring hour becomes zero.
3. The comparison averages pickups at the same hour and weekday in each zone over the final 28 training days. Both approaches skip August and September before predicting October, approximating the publication delay. Neither model sees October labels during fitting.
4. A separate model fitted on August–October produces the 12-by-168 weekly lookup table for the app. It estimates typical activity. Holiday spikes, special events and current traffic can cause substantial deviations. Model fitting runs during refresh, keeping app startup small.

Zone markers approximate locations from [NYC Open Data boundaries](https://data.cityofnewyork.us/d/8meu-9t5y). The [National Weather Service observation](https://api.weather.gov/stations/KNYC/observations/latest) is cached for ten minutes. Observations over two hours old are flagged. The feed can be unavailable.

## Deployment and maintenance

For [Streamlit Community Cloud](https://share.streamlit.io/), select the GitHub repository, branch `main`, entry point `app.py` and Python 3.11 under Advanced settings. Leave secrets empty.

```bash
docker build -t nyc-taxi .
docker run --rm -p 8501:8501 nyc-taxi
```

[Dashboard checks](.github/workflows/check.yml) runs tests and builds the Docker image on pushes and pull requests. [Refresh](.github/workflows/refresh.yml) runs on the 25th of each month at 08:22 UTC or manually through Actions. It targets two calendar months earlier, validates the snapshot and commits only forecast.json to main. It needs permission to push to main. If a source file is late, the run fails and the previous published snapshot stays available. Rerun when TLC releases the data. Check the latest month in the dashboard after a refresh.

