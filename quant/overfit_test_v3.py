"""v3 과최적화 검사. python overfit_test_v3.py main | null | cross <HF폴더>"""
import sys, glob, json, os, itertools, numpy as np, pandas as pd
from scipy.stats import norm, rankdata
import overfit_test as ot
from overfit_test_v2 import sr_, v1wf
from strategy_v3 import *
sr = ot.sr; C = .0005
def save(**k):
    f = "results/overfit_v3.json"; j = json.load(open(f)) if os.path.exists(f) else {}; j.update(k); json.dump(j, open(f, "w"), indent=1); print(k, flush=True)
BOX = [[(.3, .4, .5), (.4, .5, .6)], [(.4, .5, .6), (.5, .6, .7), (.6, .7, .9)], [(.2, .3), (.3, .5), (.5, 99.)], [(0,), (1,), (0, 1)], [(0, 1), (1, 2)], [(0,), (1,)], [(0,), (1, 4, 5), (2, 3, 6, 7), tuple(range(1, 8))]]
ME = (0, 2, 1, 2, 1, 0, 1)
def main():
    D = Data(); O = np.load("data/v2_grid.npz")["O"]; cap = np.minimum(1, .8 / np.nan_to_num(D.vol, nan=.8)).astype("f4"); O = O * cap; J = list(itertools.product(*[range(len(b)) for b in BOX])); X = np.zeros((len(J), O.shape[1]))
    col = [[np.isin(GRID2[:, a], v) for v in BOX[b]] for b, a in enumerate((0, 1, 2, 4, 5, 6, 7))]; stS = [np.isin(GRID2[:, 3], v) for v in BOX[2]]
    for n, j in enumerate(J): X[n] = O[np.logical_and.reduce([col[b][q] for b, q in enumerate(j)] + [stS[j[2]]])].mean(0)
    me = J.index(ME); yr = D.days.year.values; m = yr >= 2012; r = v3(D); assert abs(sr(pd.Series(X[me][m])) - sr(r)) < .01; Z = X[:, 21:]; rng = np.random.default_rng(0)
    bl = np.array_split(np.arange(Z.shape[1]), 16); m1 = np.array([Z[:, k].sum(1) for k in bl]); m2 = np.array([(Z[:, k] ** 2).sum(1) for k in bl]); ln = np.array([len(k) for k in bl])
    def f(c): n = ln[c].sum(); q = m1[c].sum(0) / n; return q / np.sqrt(m2[c].sum(0) / n - q * q)
    l = []
    for c in itertools.combinations(range(16), 8): c = list(c); o = [k for k in range(16) if k not in c]; l.append(rankdata(f(o))[f(c).argmax()] / (len(J) + 1))
    s = X[:, m].mean(1) / X[:, m].std(1) * 252 ** .5; save(**{"1_PBO": float(np.mean(np.array(l) <= .5)), "1_oos_rank_median": float(np.median(l)), "v3_rank_among_boxes": float((s <= s[me]).mean()), "box_sharpe_5_50_95": np.percentile(s, [5, 50, 95]).tolist()})
    a = O[:, 21:].mean(1) / O[:, 21:].std(1); N = 31104 + 1400 + 864; g = np.euler_gamma; s0 = a.std() * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e))); q = r.mean() / r.std()
    save(**{"2_DSR": float(norm.cdf((q - s0) * (len(r) - 1) ** .5 / (1 - r.skew() * q + (r.kurt() + 2) / 4 * q * q) ** .5)), "sharpe": float(sr(r))})
    nb = [n for n, j in enumerate(J) if sum(x != y for x, y in zip(j, ME)) == 1]; w = min(nb, key=lambda n: s[n]); save(**{"4_neighbor": float(s[w] / s[me]), "4_worst": str(J[w]), "4_all": np.sort(s[nb]).round(2).tolist()})
    v = v1wf(D); n = len(r); st = rng.integers(0, n - 20, (5000, n // 20 + 1)); ix = (st[..., None] + np.arange(20)).reshape(5000, -1)[:, :n]; d = sr_(r.values[ix]) - sr_(v.values[ix]); cg = np.exp(np.log1p(r.values)[ix].mean(1) * 252) - 1
    save(**{"5_boot_p5": float(np.percentile(cg, 5)), "8_P_better": float((d > 0).mean()), "8_diff_5_50_95": np.percentile(d, [5, 50, 95]).tolist(), "7_sharpe_10bp": float(sr(v3(D, .001)))})
    for top in (1, 20):
        w = np.zeros(O.shape[1]); pk = []
        for y in range(2012, 2027): p = yr < y; p[:21] = False; k = np.argsort(-X[:, p].mean(1) / X[:, p].std(1))[:top]; w[yr == y] = X[k][:, yr == y].mean(0); pk.append(J[k[0]])
        t = stats(pd.Series(w, D.days)["2012":]); save(**{f"9_wf_box_top{top}": {k: float(v) for k, v in t.items()}})
    t = stats(pd.Series(O.mean(0), D.days)["2012":]); save(**{"9_all_31104_equal": {k: float(v) for k, v in t.items()}})
def null():
    ot.D = Data(); box = {}; ot.walk_forward = lambda X, R: (box.update(X=X), (pd.Series(0.01, X.days["2012" <= X.days.strftime("%Y")]), 0))[1]; ot.run_grid = lambda X, cost: None; out = []; real = float(sr(v3(ot.D)))
    for k in range(200): ot.fake(k); out.append(float(sr(v3(box["X"]))))
    out = np.array(out); save(**{"3_null_p": float((1 + (out >= real).sum()) / 201), "3_mean_95_max": [float(out.mean()), float(np.percentile(out, 95)), float(out.max())]})
def cross(folder):
    import polars as pl; from overfit_cross import mat
    P = [("TQQQ", "SQQQ"), ("TECL", "TECS"), ("TNA", "TZA"), ("FAS", "FAZ"), ("SPXL", "SPXS")]; T = [t for p in P for t in p]; bars = pl.concat([pl.read_parquet(f).filter(pl.col("ticker").is_in(T)) for f in sorted(glob.glob(folder + "/*.parquet"))]); res = {}
    for l, s in P:
        dl, L = mat(l, bars); ds, S_ = mat(s, bars); d = dl.intersection(ds); i, j = dl.get_indexer(d), ds.get_indexer(d); b = Data.__new__(Data); b.days, b.n, b.nb = d, len(d), np.full(len(d), 390, np.int64)
        res[l] = float(sr(v3(ot.derive([np.ascontiguousarray(m[i]) for m in L], [np.ascontiguousarray(m[j]) for m in S_], b)))); print(l, round(res[l], 2), flush=True)
    save(**{"6_cross": res, "6_share": float(np.mean([v > 0 for v in res.values()]))})
if __name__ == "__main__": {"main": main, "null": null, "cross": lambda: cross(sys.argv[2])}[sys.argv[1]]()
