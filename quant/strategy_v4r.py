"""v4R: 사진 값 하나 대신, 흔든 값 M=60 묶음의 평균 CROWD 를 쓴다(사진 최적값에 기대지 않는 추정). python strategy_v4r.py"""
from strategy_v4 import *
def robust(D, C, ix, M=60, seed=7, cost=.0004, each=False):
    rng = np.random.default_rng(seed); z = []
    for _ in range(M): p, f = jitter(rng, fits=[FITS[_ % len(FITS)]]); z.append(crowd4(C, p=p, fits=f, cost=cost))
    g = lambda q: pd.Series(q, ix).reindex(D.days).fillna(0); A = [(g(a)["2012":], g(x).shift(1).fillna(0)["2012":]) for a, x in z]
    return A if each else (sum(q[0] for q in A) / M, sum(q[1] for q in A) / M)
if __name__ == "__main__":
    D = Data(); d = pd.read_parquet("data/SOXL_d.parquet"); C, ix = d.close.values, d.index; K = dict(first=1, ex=3); L = backtest(D, slip=.0005, **K); per = (("2012", "2016"), ("2017", "2021"), ("2022", "2026")); n = len(L); rng = np.random.default_rng(0); st = rng.integers(0, n - 20, (3000, n // 20 + 1)); ib = (st[..., None] + np.arange(20)).reshape(3000, -1)[:, :n]; sb = sr_(L.values[ib])
    def rep(nm, r): s = stats(r); print(f"{nm:34s} CAGR {s['CAGR']*100:5.1f} MDD {s['MDD']*100:5.1f} 샤프 {s['Sharpe']:.2f} (" + " ".join(f"{sr(r[q:w]):.2f}" for q, w in per) + f") P {(sr_(r.values[ib]) > sb).mean():.2f}", flush=True)
    rep("실전용 v3", L); A = robust(D, C, ix, 240, each=True); mean = lambda I: (sum(A[i][0] for i in I) / len(I), sum(A[i][1] for i in I) / len(I)); a, x = mean(range(60)); half = lambda a, l=L: .5 * l + .5 * a
    rep(f"평균 CROWD 단독 (비중 {x.mean():.2f})", a); rep("v4R 우선배분", combine(a, x, L)); rep("v4R 50:50", half(a)); rep("(참고) 사진값 50:50", half(crowd_on(D, C, ix)[0]))
    for nm, c, s in (("50:50 밀림 0.10%", .0004, .001), ("50:50 편도 0.07%", .0007, .0005), ("50:50 편도 0.10%", .001, .0005)): rep(nm, half(robust(D, C, ix, cost=c)[0], backtest(D, slip=s, cost=c, **K)))
    b = sr(L); one = np.array([(sr(combine(q, w, L)) > b, sr(half(q)) > b, stats(half(q))["Sharpe"]) for q, w in A]); print("개별 흔들기 240개 중 v3 보다 나은 비율: 우선배분", one[:, 0].mean().round(3), "50:50", one[:, 1].mean().round(3), "50:50 샤프 5/50/95%", np.percentile(one[:, 2], [5, 50, 95]).round(2))
    sub = np.array([[sr(combine(*mean(I), L)), sr(half(mean(I)[0]))] for I in (rng.choice(240, 20, False) for _ in range(200))]); print("20개씩 무작위 평균 200번: v3 보다 나은 비율", (sub > b).mean(0), "샤프 5%", np.percentile(sub, 5, axis=0).round(2))
    v = half(a); y = yearly(v); y.to_csv("results/v4r_yearly.csv"); print((y * 100).round(0).astype(int).T.to_string())
