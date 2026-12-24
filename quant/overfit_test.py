"""OVERFIT_CRITERIA.md 의 검사 1~5, 7 (6번은 overfit_cross.py). python overfit_test.py [가짜시장 개수]"""
import itertools, json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from strategy import *
C = .0005; SIMPLE = (.5, .3, (99., 99., 0), (.2, 2))
sr = lambda r: r.mean() / r.std() * 252 ** .5
D = None

def derive(L, S, base):
    x = Data.__new__(Data); x.days, x.nb, x.n = base.days, base.nb, base.n; x.L, x.S = L, S; i = np.arange(x.n)
    lag = lambda a: np.r_[0.0, a[:-1]]; rng = lambda M: M[1].max(1) - M[2].min(1)
    x.cL = L[3][i, x.nb - 1]; c = pd.Series(x.cL); x.RL, x.RS = lag(rng(L)), lag(rng(S))
    x.x30 = np.nan_to_num((L[3][i, x.nb - 6] / L[3][i, x.nb - 31] - 1) / (pd.Series(rng(L)) / c).rolling(20).mean().shift(1).values)
    x.dn = {k: (c < c.rolling(k).mean()).shift(1, fill_value=False).values for k in (20, 100)}
    x.vol = (c.pct_change().rolling(20).std().shift(1) * 252 ** .5).values; return x

def fake(seed):
    """장중 1분 수익률의 부호를 무작위로 뒤집는다: 변동성·오버나잇 수익은 실제 그대로, 장중 추세성만 제거."""
    sg = np.where(np.random.default_rng(seed).random(D.L[0].shape) < .5, -1., 1.); out = []
    for M in (D.L, D.S):
        O, H, Lw, Cc = map(np.log, M); prev = np.c_[O[:, 0], Cc[:, :-1]]
        dO, dH, dL_, dC = sg * (O - prev), sg * (H - prev), sg * (Lw - prev), sg * (Cc - prev); dH, dL_ = np.maximum(dH, dL_), np.minimum(dH, dL_)
        cum = np.c_[np.zeros(D.n), np.cumsum(dC, 1)[:, :-1]]
        night = np.r_[0., O[1:, 0] - Cc[np.arange(D.n - 1), D.nb[:-1] - 1]]
        day = np.cumsum(dC, 1)[np.arange(D.n), D.nb - 1]; o0 = O[0, 0] + np.cumsum(night) + np.r_[0., np.cumsum(day)[:-1]]
        b = o0[:, None] + cum; out.append([np.ascontiguousarray(np.exp(b + z)) for z in (dO, dH, dL_, dC)])
    X = derive(*out, D); r, _ = walk_forward(X, run_grid(X, cost=C)); return sr(vol_cap(X, r)), sr(vol_cap(X, pd.Series(run(X, SIMPLE, C), D.days))["2012":])

def init(): global D; D = Data()
if __name__ == "__main__":
    init(); res = {}; t = time.time()
    R = run_grid(D, cost=C); w = np.minimum(1, .8 / np.nan_to_num(D.vol, nan=.8)); R = R * w; R = R[:, 21:]; dd = D.days[21:]
    raw, _ = walk_forward(D, run_grid(D, cost=C)); v = vol_cap(D, raw); real = sr(v)
    # 1 PBO
    bl = np.array_split(np.arange(R.shape[1]), 16); m1 = np.array([R[:, b].sum(1) for b in bl]); m2 = np.array([(R[:, b] ** 2).sum(1) for b in bl]); ln = np.array([len(b) for b in bl]); lam = []
    for c in itertools.combinations(range(16), 8):
        c = list(c); o = [k for k in range(16) if k not in c]; f = lambda q: (m1[q].sum(0) / ln[q].sum()) / np.sqrt(m2[q].sum(0) / ln[q].sum() - (m1[q].sum(0) / ln[q].sum()) ** 2)
        a, b = f(c), f(o); lam.append(rankdata(b)[a.argmax()] / (len(b) + 1))
    res["1_PBO"] = float(np.mean(np.array(lam) <= .5)); print("PBO", res["1_PBO"], "표본외 순위 중앙값", np.median(lam).round(3), flush=True)
    # 2 DSR
    s = R.mean(1) / R.std(1); N = len(GRID); g = np.euler_gamma; s0 = s.std() * ((1 - g) * norm.ppf(1 - 1 / N) + g * norm.ppf(1 - 1 / (N * np.e)))
    x = v.values; q = x.mean() / x.std(); k3, k4 = pd.Series(x).skew(), pd.Series(x).kurt() + 3
    res["2_DSR"] = float(norm.cdf((q - s0) * (len(x) - 1) ** .5 / (1 - k3 * q + (k4 - 1) / 4 * q * q) ** .5)); print("DSR", res["2_DSR"], "기대 최대 샤프(연)", round(s0 * 252 ** .5, 2), "실제", round(real, 2), flush=True)
    # 4 neighbours
    f = lambda k, a, h, m: sr(vol_cap(D, pd.Series(run(D, (k, a, (99., 99., 0), (h, m)), C), D.days))["2012":])
    base = f(.5, .3, .2, 2); nb_ = {(k, a, h): f(k, a, h, 2) for k in (.4, .45, .5, .55, .6) for a in (.2, .25, .3, .4, .5) for h in (.1, .15, .2, .25, .3)}
    mn = min(nb_, key=nb_.get); res["4_neighbor"] = float(nb_[mn] / base); print("이웃 최저", mn, round(nb_[mn], 2), "대표", round(base, 2), "중앙값", round(np.median(list(nb_.values())), 2), flush=True)
    # 5 bootstrap
    rg_ = np.random.default_rng(1); n = len(x); lx = np.log1p(x); st = rg_.integers(0, n - 20, (5000, n // 20 + 1)); idx = (st[..., None] + np.arange(20)).reshape(5000, -1)[:, :n]; cg = np.exp(lx[idx].mean(1) * 252) - 1
    e = np.cumsum(lx[idx], 1); mdd = np.exp((e - np.maximum.accumulate(np.maximum(e, 0), 1)).min(1)) - 1
    res["5_boot_p5"] = float(np.percentile(cg, 5)); print("부트스트랩 CAGR 5/50/95%", np.percentile(cg, [5, 50, 95]).round(3), "MDD 5/50%", np.percentile(mdd, [5, 50]).round(3), flush=True)
    r10 = vol_cap(D, walk_forward(D, run_grid(D, cost=.001))[0]); res["7_sharpe_10bp"] = float(sr(r10)); print("0.10% 샤프", res["7_sharpe_10bp"], round(time.time() - t), "s", flush=True)
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with ProcessPoolExecutor(4, initializer=init) as ex: nul = np.array(list(ex.map(fake, range(M))))
    res["3_null_p"] = float((1 + (nul[:, 0] >= real).sum()) / (M + 1)); print("가짜시장 WF 샤프 평균/95%/최대", nul[:, 0].mean().round(2), np.percentile(nul[:, 0], 95).round(2), nul[:, 0].max().round(2), "| 고정규칙", nul[:, 1].mean().round(2), nul[:, 1].max().round(2), "p", res["3_null_p"], round(time.time() - t), "s")
    json.dump(res, open("results/overfit.json", "w"), indent=1)
