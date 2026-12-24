"""v2 과최적화 검사. python overfit_test_v2.py main | null <시작> <끝> | cross <HF폴더> | verdict"""
import sys, os, json, itertools, glob, numpy as np, pandas as pd
from scipy.stats import norm, rankdata
import overfit_test as ot
from strategy_v2 import *
C = .0005; REP1 = ot.SIMPLE; sr = ot.sr
def save(**k):
    f = "results/overfit_v2.json"; j = json.load(open(f)) if os.path.exists(f) else {}; j.update(k); json.dump(j, open(f, "w"), indent=1); print(k, flush=True)
def v1wf(D, c=C): return vol_cap(D, walk_forward(D, run_grid(D, cost=c))[0])
def main():
    D = Data(); O = np.load("data/v2_grid.npz")["O"]; cap = np.minimum(1, .8 / np.nan_to_num(D.vol, nan=.8)); X = (O * cap.astype("f4"))[:, 21:]
    pick = walk2(D, O.astype(float)); b = apply_picks(D, O, pick); a = v1wf(D); r = ((a + b) / 2); q = r.mean() / r.std()
    bl = np.array_split(np.arange(X.shape[1]), 16); m1 = np.array([X[:, k].sum(1) for k in bl], float); m2 = np.array([(X[:, k] ** 2).sum(1) for k in bl], float); ln = np.array([len(k) for k in bl]); l1 = []; l100 = []; rng = np.random.default_rng(0); combos = list(itertools.combinations(range(16), 8)); combos = [combos[i] for i in rng.choice(len(combos), 3000, False)]
    def f(c): n = ln[c].sum(); m = m1[c].sum(0) / n; return m / np.sqrt(m2[c].sum(0) / n - m * m)
    for c in combos:
        c = list(c); o = [k for k in range(16) if k not in c]; s, t = f(c), rankdata(f(o)) / (len(X) + 1); l1.append(t[s.argmax()]); l100.append(t[np.argpartition(-s, 100)[:100]].mean())
    save(**{"1_PBO": float(np.mean(np.array(l1) <= .5)), "1b_PBO_top100": float(np.mean(np.array(l100) <= .5)), "1c_oos_rank_median": float(np.median(l1))})
    s = np.r_[X.mean(1) / X.std(1), [z.mean() / z.std() for z in (run_grid(D, cost=C) * cap)[:, 21:]]]; N = 31104 + 1400 + 20; g = np.euler_gamma; s0 = s.std() * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    save(**{"2_DSR": float(norm.cdf((q - s0) * (len(r) - 1) ** .5 / (1 - r.skew() * q + (r.kurt() + 2) / 4 * q * q) ** .5)), "2_exp_max": float(s0 * 252 ** .5), "sharpe": float(sr(r))})
    R = GRID2[pick[2026][0]]; ax = [np.unique(GRID2[:, j]) for j in range(8)]; pos = lambda G: np.array([np.searchsorted(ax[j], G[:, j]) for j in range(8)]).T; d = pos(GRID2) - pos(R[None]); d[:, 7] = np.where(np.isin(GRID2[:, 7], (3, 5, 7)), GRID2[:, 7] != R[7], 9)
    nb = (np.abs(d).max(1) <= 1) & (np.abs(d).sum(1) <= 2) & (np.abs(d).sum(1) > 0); y = D.days[21:].year >= 2012; sh = X[:, y].mean(1) / X[:, y].std(1) * 252 ** .5; k = np.where(nb)[0]
    save(**{"4_neighbor": float(sh[k].min() / sh[pick[2026][0]]), "4_n": int(nb.sum()), "4_rep": R.tolist(), "4_rep_sharpe": float(sh[pick[2026][0]]), "4_worst": GRID2[k[sh[k].argmin()]].tolist(), "4_median": float(np.median(sh[k]))})
    n = len(r); st = rng.integers(0, n - 20, (5000, n // 20 + 1)); ix = (st[..., None] + np.arange(20)).reshape(5000, -1)[:, :n]; lx = np.log1p(r.values); cg = np.exp(lx[ix].mean(1) * 252) - 1
    ra, rb = r.values[ix], a.values[ix]; df = sr_(ra) - sr_(rb); save(**{"5_boot_p5": float(np.percentile(cg, 5)), "8_P_better": float((df > 0).mean()), "8_diff_5_50_95": np.percentile(df, [5, 50, 95]).tolist()})
    idx = np.unique(np.concatenate(list(pick.values()))); b10 = apply_picks(D, grid2(D, GRID2[idx], .001), pick, index=idx); save(**{"7_sharpe_10bp": float(sr((v1wf(D, .001) + b10) / 2))})
def sr_(a): return a.mean(1) / a.std(1) * 252 ** .5
SUB = np.sort(np.random.default_rng(0).choice(len(GRID2), 1000, False))
def both(X):
    O = grid2(X, GRID2[SUB], C); return float(sr((v1wf(X) + apply_picks(X, O, walk2(X, O))) / 2))
def null(a, b):
    import numba; numba.set_num_threads(1); ot.D = Data(); keep = ot.walk_forward; box = {}
    ot.walk_forward = lambda X, R: box.update(X=X, R=R) or keep(X, R); out = []
    for s in range(a, b):
        if s < 0: out.append(both(ot.D))
        else: ot.fake(s); X = box["X"]; w = vol_cap(X, keep(X, box["R"])[0]); O = grid2(X, GRID2[SUB], C); out.append(float(sr((w + apply_picks(X, O, walk2(X, O))) / 2)))
        json.dump(out, open(f"data/null_{a}.json", "w")); print(s, round(out[-1], 2), flush=True)
def cross(folder):
    import polars as pl; from overfit_cross import mat
    P = [("TQQQ", "SQQQ"), ("TECL", "TECS"), ("TNA", "TZA"), ("FAS", "FAZ"), ("SPXL", "SPXS")]; T = [t for p in P for t in p]
    bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(T)) for f in sorted(glob.glob(folder + "/*.parquet"))]); pk = walk2(Data(), np.load("data/v2_grid.npz")["O"].astype(float)); R = GRID2[pk[2026][:1]]; res = {}
    for l, s in P:
        dl, L = mat(l, bars); ds, S_ = mat(s, bars); d = dl.intersection(ds); i, j = dl.get_indexer(d), ds.get_indexer(d); b = Data.__new__(Data); b.days, b.n, b.nb = d, len(d), np.full(len(d), 390, np.int64)
        X = ot.derive([np.ascontiguousarray(m[i]) for m in L], [np.ascontiguousarray(m[j]) for m in S_], b); z = [vol_cap(X, pd.Series(v, d))["2012":] for v in (run(X, REP1, C), grid2(X, R, C)[0])]; res[l] = [float(sr(z[0])), float(sr(z[1])), float(sr((z[0] + z[1]) / 2)), len(d)]; print(l, s, "샤프 v1/v2신규/결합/일수", np.round(res[l], 2), flush=True)
    save(**{"6_cross": res, "6_share": float(np.mean([v[2] > 0 for v in res.values()]))})
def verdict():
    j = json.load(open("results/overfit_v2.json")); f = {int(x.split("null_")[1][:-5]): json.load(open(x)) for x in glob.glob("data/null_*.json")}; real = f[-1][0]; n = np.array([v for k, w in f.items() for v in (w[1:] if k == -1 else w)])
    save(**{"3_null_p": float((1 + (n >= real).sum()) / (len(n) + 1)), "3_real_sub": real, "3_n": len(n), "3_null_mean_max": [float(n.mean()), float(n.max())]}); j = json.load(open("results/overfit_v2.json"))
    ok = [j["1_PBO"] <= .25, j["2_DSR"] >= .95, j["3_null_p"] < .05, j["4_neighbor"] >= .6, j["5_boot_p5"] > .2, j["6_share"] > .5, j["7_sharpe_10bp"] >= 1]; print("1~7 통과:", ok, sum(ok), "/ 8번:", j["8_P_better"] >= .9)
if __name__ == "__main__":
    c = sys.argv[1]; main() if c == "main" else null(int(sys.argv[2]), int(sys.argv[3])) if c == "null" else cross(sys.argv[2]) if c == "cross" else verdict()
