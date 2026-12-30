"""Skip already published months and leave the last snapshot intact on failure."""
import json
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from build import build

if __name__ == "__main__":
    current = pd.Period(json.loads(Path("forecast.json").read_text())["latest"], freq="M")
    target = pd.Period(pd.Timestamp.now("America/New_York").strftime("%Y-%m"), freq="M") - 2
    if target > current:
        with threadpool_limits(limits=1):
            build(target)

