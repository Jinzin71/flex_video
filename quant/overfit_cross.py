"""검사 6: 규칙·파라미터를 전혀 바꾸지 않고 다른 3배 ETF 에 적용. 인자: HF 월별 parquet 폴더"""
import sys, glob, json, numpy as np, pandas as pd, polars as pl
from fetch_data import yahoo
from strategy import run, vol_cap, Data
from overfit_test import sr, SIMPLE, C, derive
def mat(s, bars):
    yahoo(s); y = pd.read_parquet(f"data/{s}_d.parquet"); q = bars.filter(pl.col("ticker") == s).unique("timestamp").sort("timestamp").to_pandas()
    t = q.timestamp.dt.tz_convert("America/New_York"); q["m"] = t.dt.hour * 60 + t.dt.minute - 570; q["day"] = t.dt.tz_localize(None).dt.normalize(); q = q[(q.m >= 0) & (q.m < 390)]
    out = []; days = []
    for d, g in q.groupby("day"):
        if d not in y.index or len(g) < 60: continue
        f = np.median([y.high[d] / g.high.max(), y.low[d] / g.low.min(), y.close[d] / g.close.iloc[-1]]); k = np.arange(390); a = np.full((4, 390), np.nan); a[:, g.m.values] = g[["open", "high", "low", "close"]].values.T * f
        c = pd.Series(a[3]).ffill().fillna(y.open[d]).values
        for j in range(4): a[j] = np.where(np.isnan(a[j]), np.r_[y.open[d], c[:-1]], a[j])
        a = np.clip(a, y.low[d], y.high[d]); a[0, 0] = y.open[d]; a[3, -1] = y.close[d]; out.append(a); days.append(d)
    M = np.array(out).transpose(1, 0, 2); return pd.DatetimeIndex(days), [np.ascontiguousarray(M[j]) for j in range(4)]
if __name__ == "__main__":
    T = ["TQQQ", "TECL", "TNA", "FAS", "SPXL", "UPRO", "LABU", "ERX"]; bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(T)) for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"))]); res = {}
    for s in T:
        d, M = mat(s, bars); b = Data.__new__(Data); b.days, b.n = d, len(d); b.nb = np.full(len(d), 390); X = derive(M, M, b)
        r = vol_cap(X, pd.Series(run(X, SIMPLE, C), d)); r = r["2012":]; r0 = vol_cap(X, pd.Series(run(X, SIMPLE, 0.), d))["2012":]
        res[s] = float(sr(r)); print(s, len(d), "샤프 0.05%", round(sr(r), 2), "| 비용0", round(sr(r0), 2), "CAGR", round(((1 + r).prod() ** (252 / len(r)) - 1) * 100, 1), flush=True)
    v = float(np.mean([x > 0 for x in res.values()])); print("양수 비율", v); j = json.load(open("results/overfit.json")); j["6_cross_share"] = v; j["cross"] = res; json.dump(j, open("results/overfit.json", "w"), indent=1)
