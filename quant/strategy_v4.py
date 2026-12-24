"""v4 = 복원 CROWD(배수 티어 눌림매수) 우선 + 남은 현금으로 실전용 v3. python strategy_v4.py [HF폴더 (다른 ETF 검사)]
crowd_fits.json: 사진의 연도별 수익률·낙폭에 맞춰 역추정한 4개 복원본. 하나를 고르지 않고 평균한다."""
import sys, json, glob
from tier import *
from strategy import Data, stats, yearly
from live import backtest
import overfit_test as ot
from overfit_test_v2 import sr_
sr = ot.sr; FITS = json.load(open("crowd_fits.json"))
def crowd4(c, p=PH, fits=FITS, cost=.0004, s0=200):
    """종가 배열 -> 일수익, 종가 직후 투자비중 (4개 복원본 평균)"""
    R, B = feats(c, p); a = np.zeros(len(c)); x = a.copy()
    for f in fits:
        r, e = np.zeros(len(c)), np.zeros(len(c)); tier(c, R, B, p, TIER, np.array(f["W"]), np.array(f["g"]), np.array(f["H"], np.int64), np.array(f["whole"], np.int64), cost, s0, r, e, f["rebuy"]); a += r; x += e
    return a / len(fits), x / len(fits)
def crowd_on(D, c=None, idx=None, **k):
    a, x = crowd4(D.cL if c is None else c, **k); i = D.days if idx is None else idx; g = lambda z: pd.Series(z, i).reindex(D.days).fillna(0)
    return g(a)["2012":], g(x).shift(1).fillna(0)["2012":]
def combine(a, xp, l): return a + (1 - xp) * l
def jitter(rng, p=PH, fits=FITS):
    p = p.copy(); p[:, 0] = np.maximum(3, np.round(p[:, 0] * rng.uniform(.75, 1.33, 4))); p[:, 1] = np.where(p[:, 1] > 0, p[:, 1] + rng.uniform(-.1, .1, 4), 0); p[:, 2] = np.where(p[:, 2] < 1, p[:, 2] + rng.uniform(-.1, .1, 4), 1); p[:, 3] += rng.uniform(-.007, .007, 4)
    k = p[:, 4] > 0; q = p[:, 5] / np.maximum(p[:, 4], 1); p[k, 4] = np.maximum(3, np.round(p[k, 4] * rng.uniform(.75, 1.33, k.sum()))); p[k, 5] = np.clip(np.round(p[k, 4] * q[k]), 1, p[k, 4]); t = p[:, 6] > -1; p[t, 6] *= rng.uniform(.67, 1.33, t.sum())
    return p, [dict(g=(np.array(f["g"]) * rng.uniform(.8, 1.2, 4)).tolist(), H=[max(1, round(h * rng.uniform(.75, 1.33))) for h in f["H"]], W=np.clip(np.array(f["W"]) * rng.uniform(.75, 1.33, 4), 0, 1).tolist(), whole=f["whole"], rebuy=f["rebuy"]) for f in fits]
if __name__ == "__main__":
    D = Data(); d = pd.read_parquet("data/SOXL_d.parquet"); C, ix = d.close.values, d.index; K = dict(first=1, ex=3); L = backtest(D, slip=.0005, **K); a, xp = crowd_on(D, C, ix); v = combine(a, xp, L)
    n = len(L); rng = np.random.default_rng(0); st = rng.integers(0, n - 20, (3000, n // 20 + 1)); ib = (st[..., None] + np.arange(20)).reshape(3000, -1)[:, :n]; sb = sr_(L.values[ib]); per = (("2012", "2016"), ("2017", "2021"), ("2022", "2026")); H = lambda r: [sr(r[q:w]) for q, w in per]; P = lambda r: float((sr_(r.values[ib]) > sb).mean())
    def rep(nm, r): s = stats(r); print(f"{nm:36s} CAGR {s['CAGR']*100:5.1f} MDD {s['MDD']*100:5.1f} 샤프 {s['Sharpe']:.2f} (" + " ".join(f"{q:.2f}" for q in H(r)) + f") P {P(r):.2f}", flush=True)
    rep("실전용 v3", L); rep(f"복원 CROWD 단독 (비중 {xp.mean():.2f})", a); print("상관", round(float(np.corrcoef(a, L)[0, 1]), 2)); rep("v4", v)
    for w in (.3, .5, .7): rep(f"고정배분 v3 {1-w:.1f} + CROWD {w:.1f}", (1 - w) * L + w * a)
    for nm, c, s in (("v4 밀림 없음", .0004, 0.), ("v4 밀림 0.10%", .0004, .001), ("v4 편도 0.07%", .0007, .0005), ("v4 편도 0.10%", .001, .0005), ("v4 편도 0.25%", .0025, .0005)): rep(nm, combine(*crowd_on(D, C, ix, cost=c), backtest(D, slip=s, cost=c, **K)))
    z = []
    for _ in range(200): p, f = jitter(rng); q, w = crowd_on(D, C, ix, p=p, fits=f); r = combine(q, w, L); s = stats(r); z.append((sr(q), sr(r), s["CAGR"], s["MDD"]))
    z = np.array(z); c_ = float((z[:, 1] > sr(L)).mean()); print("흔들기 200개 5/50/95%: CROWD 단독 샤프", np.percentile(z[:, 0], [5, 50, 95]).round(2), "결합 샤프", np.percentile(z[:, 1], [5, 50, 95]).round(2), "결합 CAGR", np.percentile(z[:, 2], [5, 50, 95]).round(2), "MDD", np.percentile(z[:, 3], [5, 50, 95]).round(2), "| 사진값 단독 순위", (z[:, 0] < sr(a)).mean())
    y = yearly(v); y.to_csv("results/v4_yearly.csv"); v.rename("v4").to_csv("results/v4_daily.csv"); print((y * 100).round(0).astype(int).T.to_string()); k = 0
    if len(sys.argv) > 1:
        import polars as pl; from overfit_cross import mat
        E = [("TQQQ", "SQQQ"), ("TECL", "TECS"), ("TNA", "TZA"), ("FAS", "FAZ"), ("SPXL", "SPXS")]; Q = [t for q in E for t in q]; bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(Q)) for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"))])
        for l, s in E:
            dl, L_ = mat(l, bars); ds, S_ = mat(s, bars); t = dl.intersection(ds); i, j = dl.get_indexer(t), ds.get_indexer(t); X = Data.__new__(Data); X.days, X.n, X.nb = t, len(t), np.full(len(t), 390, np.int64)
            X = ot.derive([np.ascontiguousarray(m[i]) for m in L_], [np.ascontiguousarray(m[j]) for m in S_], X); y_ = pd.read_parquet(f"data/{l}_d.parquet"); b = backtest(X, slip=.0005, **K); q, w = crowd_on(X, y_.close.values, y_.index); r = combine(q, w, b); k += sr(r) > sr(b); print(l, "v3", round(sr(b), 2), "CROWD", round(sr(q), 2), "v4", round(sr(r), 2), flush=True)
    print("(a)", P(v), "(b)", all(q >= w for q, w in zip(H(v), H(L))), "(c)", c_, "(d)", k, "/5 -> 채택", P(v) >= .9 and all(q >= w for q, w in zip(H(v), H(L))) and c_ >= .9 and k >= 3)
