"""v1 (돌파 0.5R, 손절 0.3R, 마감반전) 에 부가 기능을 하나씩 붙여 비교. python v1_addon.py [HF폴더]"""
import sys, glob, numpy as np, pandas as pd
from strategy import Data, run, walk_forward, run_grid, vol_cap, stats
from strategy_v2 import signals
from crowd import ratio
from live import account, weight, backtest
from overfit_test_v2 import sr_
import overfit_test as ot
sr = ot.sr
def lagratio(D, n): q = np.nan_to_num(ratio(D.cL, n), nan=.5); return np.r_[.5, q[:-1]]
def v1(D, kl=(.5,), ks=None, filt=False, sig=("x",), cost=.0004, slip=.0005, first=1, ex=3, sts=.3, raw=False):
    """ks=None 이면 SOXS 없음. sig: x 막판급락, r5 5일하락, p5 5일 수익자비율<=33% 이면서 전일보다 0.7% 이상 하락(사진 엔진1)"""
    sg = signals(D); I = np.arange(D.n); c55 = D.L[3][I, D.nb - 6]; pc = np.r_[D.cL[0], D.cL[:-1]]
    S = {"x": sg[1], "r5": sg[5], "p5": np.where((sg[1] == 0) & (lagratio(D, 5) <= .33) & (c55 <= pc * .993), 1, sg[1]), "ibs": sg[4]}
    T = [(a, b, z) for a, b in zip(kl, ks or (99.,) * len(kl)) for z in sig]; RS = D.RS if ks else np.zeros(D.n)
    if filt: RS = np.where(lagratio(D, 62) < .5, RS, 0.)
    r, _, _ = account(*D.L, *D.S, D.nb, D.RL, RS, np.ones(D.n) if raw else weight(D.vol), np.array([S[t[2]] for t in T]).astype(np.int64), np.array([(0, 2)] * len(T), np.int64), cost, slip, first, ex, np.array([t[0] for t in T]), np.array([t[1] for t in T]), np.full(len(T), 1 / len(T)), .3, sts)
    return pd.Series(r, D.days)["2012":]
A, B = (.4, .5, .6), (.6, .7, .9)
V = {"분할 .4/.5/.6 (주 후보)": dict(kl=A), "분할 .3/.5/.7": dict(kl=(.3, .5, .7)), "분할 .3/.4/.5": dict(kl=(.3, .4, .5)), "+SOXS .7": dict(ks=(.7,)), "+SOXS .7 필터": dict(ks=(.7,), filt=True),
     "+5일하락 신호": dict(sig=("r5",)), "+수익자비율 엔진1 신호": dict(sig=("p5",)), "+IBS 신호": dict(sig=("ibs",)), "신호 3종 균등(x,r5,ibs)": dict(sig=("x", "r5", "ibs")),
     "분할+SOXS필터": dict(kl=A, ks=B, filt=True), "분할+신호3종": dict(kl=A, sig=("x", "r5", "ibs")), "전부(분할+SOXS필터+신호3종)": dict(kl=A, ks=B, filt=True, sig=("x", "r5", "ibs"))}
if __name__ == "__main__":
    D = Data(); g = run(D, (.5, .3, (99., 99., 0), (.2, 2)), .0005); d = np.abs(v1(D, cost=.0005, slip=0., first=0, ex=0, raw=True).values - pd.Series(g, D.days)["2012":].values).max(); print("기존 v1 엔진과 최대 일차이", d); assert d < 1e-9
    b = v1(D); n = len(b); rng = np.random.default_rng(0); st = rng.integers(0, n - 20, (3000, n // 20 + 1)); ix = (st[..., None] + np.arange(20)).reshape(3000, -1)[:, :n]; sb = sr_(b.values[ix]); per = (("2012", "2016"), ("2017", "2021"), ("2022", "2026")); hb = [sr(b[x:y]) for x, y in per]
    def rep(nm, r, test=True):
        s = stats(r); h = [sr(r[x:y]) for x, y in per]; p = (sr_(r.values[ix]) > sb).mean() if test else 0; print(f"{nm:34s} CAGR {s['CAGR']*100:5.1f} MDD {s['MDD']*100:5.1f} 샤프 {s['Sharpe']:.2f} (" + " ".join(f"{q:.2f}" for q in h) + ")" + (f" P {p:.2f} 채택 {p >= .9 and all(q >= w for q, w in zip(h, hb))}" if test else ""), flush=True)
    rep("v1 대표규칙 (현실 체결)", b, False)
    for k, a in V.items(): rep(k, v1(D, **a))
    L = backtest(D, first=1, ex=3, slip=.0005); rep("참고: 실전용 v3", L, False); print("밀림 없음/0.10%:")
    for k in ("분할 .4/.5/.6 (주 후보)", "전부(분할+SOXS필터+신호3종)"): rep(k + " 0", v1(D, slip=0., **V[k]), False); rep(k + " .1%", v1(D, slip=.001, **V[k]), False)
    rep("v1 워크포워드 원본(이상적 체결)", vol_cap(D, walk_forward(D, run_grid(D, cost=.0004))[0]), False)
    if len(sys.argv) > 1:
        import polars as pl; from overfit_cross import mat
        P = [("TQQQ", "SQQQ"), ("TECL", "TECS"), ("TNA", "TZA"), ("FAS", "FAZ"), ("SPXL", "SPXS")]; Q = [t for q in P for t in q]; bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(Q)) for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"))]); K = list(V); res = {}
        for l, s in P:
            dl, L_ = mat(l, bars); ds, S_ = mat(s, bars); t = dl.intersection(ds); i, j = dl.get_indexer(t), ds.get_indexer(t); X = Data.__new__(Data); X.days, X.n, X.nb = t, len(t), np.full(len(t), 390, np.int64)
            X = ot.derive([np.ascontiguousarray(m[i]) for m in L_], [np.ascontiguousarray(m[j]) for m in S_], X); res[l] = {"v1": sr(v1(X)), **{k: sr(v1(X, **V[k])) for k in K}}
        print(pd.DataFrame(res).round(2).to_string())
