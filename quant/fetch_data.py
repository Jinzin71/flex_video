"""데이터 수집 (결과는 data/ 에 저장, git 제외)
  일봉  : Yahoo Finance (분할조정 OHLC, 공식 시가/종가)
  1분봉 : Hugging Face mito0o852/OHLCV-1m (~2026-02) + TwelveData (이후, 환경변수 TWELVEDATA_API_KEY)
"""
import json, os, subprocess, time, urllib.parse as up, urllib.request as ur
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, polars as pl

SYMS = ["SOXL", "SOXS"]; TAIL = "2026-03-01"
os.makedirs("data/hf", exist_ok=True)

def yahoo(s):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{s}?interval=1d&period1=1262304000&period2={int(time.time())}"
    j = json.load(ur.urlopen(ur.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))["chart"]["result"][0]
    d = pd.DataFrame({k: j["indicators"]["quote"][0][k] for k in ("open", "high", "low", "close")},
                     index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None))
    d.dropna().to_parquet(f"data/{s}_d.parquet")

def hf_month(m):
    out, tmp = f"data/hf/{m}.parquet", f"data/hf/{m}.tmp"
    if os.path.exists(out): return
    url = f"https://huggingface.co/datasets/mito0o852/OHLCV-1m/resolve/main/data/ohlcv_{m}.parquet"
    for _ in range(10):
        if subprocess.run(["curl", "-sSfL", "-m", "300", "-o", tmp, url]).returncode == 0:
            pl.scan_parquet(tmp).filter(pl.col("ticker").is_in(SYMS)).collect().write_parquet(out); os.remove(tmp); return
        time.sleep(20)
    raise RuntimeError(m)

def twelve(s):
    rows, end = [], None
    while end is None or end >= TAIL:
        q = dict(symbol=s, interval="1min", outputsize=5000, timezone="America/New_York", apikey=os.environ["TWELVEDATA_API_KEY"])
        if end: q["end_date"] = end
        v = json.load(ur.urlopen("https://api.twelvedata.com/time_series?" + up.urlencode(q), timeout=40)).get("values")
        if not v: time.sleep(20); continue
        rows += v; end = v[-1]["datetime"]; time.sleep(8)          # 무료 한도: 분당 8회
    d = pd.DataFrame(rows).drop_duplicates("datetime").sort_values("datetime")
    d[["open", "high", "low", "close", "volume"]] = d[["open", "high", "low", "close", "volume"]].astype(float)
    d.to_parquet(f"data/{s}_1mtail.parquet")

def build(s):
    q = pl.concat([pl.scan_parquet(f"data/hf/{f}").filter(pl.col("ticker") == s)
                   .select(pl.col("timestamp").dt.cast_time_unit("ns").dt.convert_time_zone("UTC").alias("t"), "open", "high", "low", "close")
                   for f in sorted(os.listdir("data/hf")) if f.endswith(".parquet")]).collect().sort("t").to_pandas()
    q["t"] = q.t.dt.tz_convert("America/New_York").dt.tz_localize(None)
    a = pd.read_parquet(f"data/{s}_1mtail.parquet"); a["t"] = pd.to_datetime(a.datetime)
    q = pd.concat([q[q.t < TAIL], a[a.t >= TAIL][["t", "open", "high", "low", "close"]]])
    q["d"] = q.t.dt.normalize(); q["b"] = q.t.dt.hour * 60 + q.t.dt.minute - 570
    q = q[(q.b >= 0) & (q.b < 390)].drop_duplicates(["d", "b"])
    Y = pd.read_parquet(f"data/{s}_d.parquet")
    e = q.groupby("d").agg(h=("high", "max"), l=("low", "min"), c=("close", "last")).join(Y, how="inner")
    f = pd.concat([e.high / e.h, e.low / e.l, e.close / e.c], axis=1).median(axis=1)      # 분할조정 계수
    q = q.merge(pd.DataFrame({"f": f, "YH": e.high, "YL": e.low}), left_on="d", right_index=True)
    for k in ("open", "high", "low", "close"): q[k] = (q[k] * q.f).clip(q.YL, q.YH)       # 공식 범위 밖 오류틱 제거
    q[["d", "b", "open", "high", "low", "close"]].to_parquet(f"data/{s}_m1.parquet")

if __name__ == "__main__":
    for s in SYMS: yahoo(s)
    ms = [f"{y}-{m:02d}" for y in range(2010, 2027) for m in range(1, 13) if f"{y}-{m:02d}" < TAIL[:7]]
    with ThreadPoolExecutor(4) as ex: list(ex.map(hf_month, ms))
    for s in SYMS: twelve(s)
    for s in SYMS: build(s)
