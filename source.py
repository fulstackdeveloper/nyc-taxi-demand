"""Read only pickup columns from monthly TLC Parquet files."""
import io
import time
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import requests

RAW = Path("raw")
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_"


class RemoteFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.pos = 0
        self.session = requests.Session()
        self.length = int(self.range_request(0, 0).headers["Content-Range"].split("/")[-1])

    def range_request(self, start, end):
        for attempt in range(4):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end-start+1:
                    raise ValueError("Incomplete range response")
                return r
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.length][whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.pos + size, self.length)
        if self.pos >= end:
            return b""
        result = self.range_request(self.pos, end-1).content
        self.pos = end
        return result


def aggregate(month):
    RAW.mkdir(exist_ok=True)
    cache = RAW / f"{month}.csv"
    if cache.exists():
        return pd.read_csv(cache, parse_dates=["time"])
    with RemoteFile(URL + str(month) + ".parquet") as src:
        file = pq.ParquetFile(src)
        frames = []
        for batch in file.iter_batches(columns=["tpep_pickup_datetime", "PULocationID"], use_threads=False):
            df = batch.to_pandas()
            df.columns = ["time", "zone"]
            df = df[df.time.dt.to_period("M") == month].copy()
            df["time"] = df.time.dt.floor("h")
            frames.append(df.groupby(["time", "zone"]).size().rename("rides"))
    counts = pd.concat(frames).groupby(level=[0, 1]).sum().reset_index()
    if counts.time.nunique() < month.days_in_month * 24 - 2:
        raise ValueError(f"Incomplete month {month}")
    counts.to_csv(cache, index=False)
    print(month, counts.rides.sum(), flush=True)
    return counts


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(aggregate, pd.period_range("2026-05", "2026-10", freq="M")))

