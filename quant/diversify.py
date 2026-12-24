"""SOXL 전략과 TQQQ·TECL 전략 분산. python diversify.py HF폴더. SOXL 에서 정한 숫자를 그대로 사용, 매일 비중 재조정 가정.
TECS 분봉은 2018년까지 결측일이 많아(하루 60개 미만) TECL 은 결측 없는 2019년부터만 쓴다."""
from strategy_v4 import *
import polars as pl
from overfit_cross import mat
K = dict(first=1, ex=3, slip=.0005)
def pair(l, s, folder):
    bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in([l, s])) for f in sorted(glob.glob(folder + "/*.parquet"))])
    dl, L_ = mat(l, bars); ds, S_ = mat(s, bars); t = dl.intersection(ds); i, j = dl.get_indexer(t), ds.get_indexer(t); X = Data.__new__(Data); X.days, X.n, X.nb = t, len(t), np.full(len(t), 390, np.int64)
    return ot.derive([np.ascontiguousarray(m[i]) for m in L_], [np.ascontiguousarray(m[j]) for m in S_], X)
def legs(D, tk): d = pd.read_parquet(f"data/{tk}_d.parquet"); b = backtest(D, **K); a, x = crowd_on(D, d.close.values, d.index); return dict(v3=b, crowd=a, v4=combine(a, x, b)), d
if __name__ == "__main__":
    T0 = "2019"; R = {"SOXL": legs(Data(), "SOXL")[0]}; X = {l: pair(l, s, sys.argv[1]) for l, s in (("TQQQ", "SQQQ"), ("TECL", "TECS"))}
    for l in X:
        R[l], d = legs(X[l], l); lo = "2012" if l == "TQQQ" else T0; cal = d.index[(d.index >= lo) & (d.index <= X[l].days[-1])]; print(l, lo, "이후 거래일", len(cal), "분봉 결측일", len(cal.difference(X[l].days)))
        if l == "TECL": R[l] = {k: v[T0:] for k, v in R[l].items()}
    f = lambda r: (lambda s: f"CAGR {s['CAGR']*100:6.1f} MDD {s['MDD']*100:5.1f} 샤프 {s['Sharpe']:.2f}")(stats(r))
    for t in X: print("\n==", t); [print(f"{k:6s}", f(R[t][k])) for k in R[t]]; print((pd.concat({k: yearly(R[t][k]) for k in ("v4", "v3", "crowd")}, axis=1) * 100).round(0).astype(int).to_string())
    def comb(ts, W, per):
        for k in ("v3", "v4"):
            M = pd.concat({t: R[t][k] for t in ts}, axis=1).dropna(); s0 = M.SOXL; n = len(M); rng = np.random.default_rng(0); st = rng.integers(0, n - 20, (3000, n // 20 + 1)); ib = (st[..., None] + np.arange(20)).reshape(3000, -1)[:, :n]; sb = sr_(s0.values[ib]); H = lambda r: [round(float(sr(r[a:b])), 2) for a, b in per]
            print("\n==", k, M.index[0].date(), M.index[-1].date(), n, "상관", {f"{a}-{b}": round(M[a].corr(M[b]), 2) for i, a in enumerate(ts) for b in ts[i + 1:]}); print(f"{'SOXL 100':16s}", f(s0), H(s0))
            for nm, w in W.items():
                r = M @ np.array(w); P = (sr_(r.values[ib]) > sb).mean(); q = r.std() / s0.std(); print(f"{nm:16s}", f(r), H(r), f"P {P:.2f} 채택 {P >= .9 and all(sr(r[a:b]) >= sr(s0[a:b]) for a, b in per)} | 변동성 맞춘 SOXL {q:.2f}:", f(q * s0))
            r = M @ np.array(list(W.values())[0]); print((pd.concat({"분산": yearly(r), "SOXL": yearly(s0)}, axis=1) * 100).round(0).astype(int).T.to_string())
    comb(["SOXL", "TQQQ", "TECL"], {"50/25/25 주후보": (.5, .25, .25), "1/3씩": (1/3,) * 3, "SOXL50 TQQQ50": (.5, .5, 0), "SOXL50 TECL50": (.5, 0, .5)}, (("2019", "2021"), ("2022", "2023"), ("2024", "2026")))
    comb(["SOXL", "TQQQ"], {"SOXL50 TQQQ50": (.5, .5), "SOXL70 TQQQ30": (.7, .3)}, (("2012", "2016"), ("2017", "2021"), ("2022", "2026")))
    from v1_addon import v1, V
    Q = X["TECL"]; g = lambda r: round(float(sr(r[T0:])), 2); print("\nTECL 재확인(2019~): 한 가격", g(backtest(Q, **K, kl=(.4,), ks=(.7,))), "3단계", g(backtest(Q, **K)), "SOXS형 필터", g(backtest(Q, **K, filt=True)), "| v1", g(v1(Q)), "v1+신호3종", g(v1(Q, **V["신호 3종 균등(x,r5,ibs)"])))
