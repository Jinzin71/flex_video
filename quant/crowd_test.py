"""수익자 비율 필터 검사: SOXS 돌파는 전일 종가 기준 SOXL n일 수익자 비율 < h 일 때만.
채택 조건(계산 전 고정): (a) 이웃 (n,h) 80% 이상에서 샤프 개선, (b) 짝지은 부트스트랩 P(개선) >= .90, (c) 다른 정·역 ETF 5쌍 중 3쌍 이상 개선"""
import sys, glob, copy, json
from strategy_v3 import *
from crowd import ratio
from overfit_test_v2 import sr_
import overfit_test as ot
sr = ot.sr
def filt(X, n, h):
    q = np.nan_to_num(ratio(X.cL, n), nan=0.); q = np.r_[0., q[:-1]]; Y = copy.copy(X); Y.RS = np.where(q < h, X.RS, 0.); return Y
if __name__ == "__main__":
    D = Data(); b = v3(D); r = v3(filt(D, 62, .5)); T = {(n, h): sr(v3(filt(D, n, h))) - sr(b) for n in (20, 40, 62, 80, 100, 150) for h in (.3, .4, .5, .6, .7)}
    print(pd.Series(T).unstack().round(3).to_string()); a = float(np.mean([x > 0 for x in T.values()])); rng = np.random.default_rng(0); n = len(b); st = rng.integers(0, n - 20, (5000, n // 20 + 1)); ix = (st[..., None] + np.arange(20)).reshape(5000, -1)[:, :n]
    d = sr_(r.values[ix]) - sr_(b.values[ix]); p = float((d > 0).mean()); print("(a)", round(a, 2), "(b)", round(p, 3), flush=True)
    import polars as pl; from overfit_cross import mat
    P = [("TQQQ", "SQQQ"), ("TECL", "TECS"), ("TNA", "TZA"), ("FAS", "FAZ"), ("SPXL", "SPXS")]; A = [t for q in P for t in q]; bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(A)) for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"))]); c = {}
    for l, s in P:
        dl, L = mat(l, bars); ds, S_ = mat(s, bars); t = dl.intersection(ds); i, j = dl.get_indexer(t), ds.get_indexer(t); B = Data.__new__(Data); B.days, B.n, B.nb = t, len(t), np.full(len(t), 390, np.int64)
        X = ot.derive([np.ascontiguousarray(m[i]) for m in L], [np.ascontiguousarray(m[j]) for m in S_], B); c[l] = [float(sr(v3(X))), float(sr(v3(filt(X, 62, .5))))]; print(l, np.round(c[l], 2), flush=True)
    k = sum(v[1] > v[0] for v in c.values()); ok = a >= .8 and p >= .9 and k >= 3; print("(c)", k, "/5  채택:", ok); json.dump({"a": a, "b": p, "c": c, "adopt": bool(ok)}, open("results/crowd_filter.json", "w"), indent=1)
    for q in (.0005, .001): s = stats(v3(filt(D, 62, .5), q)); print(q, {k: round(float(v), 3) for k, v in s.items()})
