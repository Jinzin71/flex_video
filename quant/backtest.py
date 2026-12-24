"""python backtest.py -> results/ 에 표 저장"""
import json
import numpy as np, pandas as pd
from strategy import *
TARGET = dict(zip(range(2010, 2027), [(128.8,-31.6),(132.6,-20.6),(171.7,-23.5),(164,-16.1),(125.4,-12.5),(-3.8,-33),(163.6,-20.4),(149.1,-10.4),(26.7,-26.5),
    (254.9,-39.1),(1177.7,-28.6),(180.3,-21.4),(598.4,-41.7),(237.8,-29.7),(179.6,-26.8),(260.9,-28.3),(825.7,-35)]))
D = Data(); P = lambda n, s: print(f"{n:52s} CAGR {s['CAGR']*100:6.1f}%  MDD {s['MDD']*100:6.1f}%  Sharpe {s['Sharpe']:.2f}", flush=True)
bh = pd.Series(D.cL, D.days).pct_change().fillna(0)["2012":]; P("SOXL 단순보유 (2012~2026)", stats(bh))
keep = {}
print("\n[워크포워드 2012~2026]  편도비용별, 변동성캡 0.8")
for c in (0., .0005, .001, .0025):
    R = run_grid(D, cost=c); r, picks = walk_forward(D, R); v = vol_cap(D, r); keep[c] = v
    P(f"편도 {c*100:.2f}%", stats(v)); P(f"   캡 없음", stats(r))
    if c == .0005: P5, R5, raw5 = picks, R, r
    if c == .001: P10 = picks; P("   2012-2019", stats(v[:"2019"])); P("   2020-2026", stats(v["2020":]))
    if c == .0005: P("   2012-2019", stats(v[:"2019"])); P("   2020-2026", stats(v["2020":]))
print("\n[스트레스, 편도 0.05%]")
P("돌파/손절 체결에 추가 슬리피지 0.10%", stats(vol_cap(D, walk_forward(D, run_grid(D, cost=.0005, slip=.001))[0])))
i0 = [i for i, g in enumerate(GRID) if g[3][1] == 0]; P("마감반전 규칙 제외(2020년 이후를 보고 추가한 규칙)", stats(vol_cap(D, walk_forward(D, R5[i0])[0])))
i1 = [i for i, g in enumerate(GRID) if g[2][2] == 0 and g[3][1] < 3]; P("SOXS 완전 제외 (SOXL만)", stats(vol_cap(D, walk_forward(D, R5[i1])[0])))
for cap in (.5, .65, 1., 1.2): P(f"변동성캡 {cap}", stats(vol_cap(D, raw5, cap)))
x = keep[.0005]; P("최고 수익일 10일 제외", stats(x.drop(x.nlargest(10).index)))
print("\n[과최적화 상한] 전 기간을 다 보고 고른 최적 조합 (실전 불가능한 수치)")
for c in (0., .0005):
    R = run_grid(D, cost=c); s = [stats(pd.Series(q, D.days)) for q in R]; b = max(range(len(s)), key=lambda i: s[i]["CAGR"]); m = max((i for i in range(len(s)) if s[i]["MDD"] > -.42), key=lambda i: s[i]["CAGR"])
    P(f"비용 {c*100:.2f}% CAGR 최대 {GRID[b]}", s[b]); P(f"비용 {c*100:.2f}% MDD 42% 이내 {GRID[m]}", s[m])
simple = (.5, .3, (99., 99., 0), (.2, 2)); print("\n[단순 고정규칙]", simple)
for c in (.0005, .001):
    r, h, nt = run(D, simple, c, full=True); q = vol_cap(D, pd.Series(r, D.days)); P(f"2010~2026 편도 {c*100:.2f}% (연 {nt/16.8:.0f}회 매매)", stats(q))
    if c == .0005: S5 = q
T = pd.concat({"target": pd.DataFrame(TARGET, index=["ret", "mdd"]).T / 100, "wf_0.05%": yearly(keep[.0005]), "wf_0.10%": yearly(keep[.001]), "simple_0.05%": yearly(S5)}, axis=1)
T.columns = ["_".join(c) for c in T.columns]; T.round(4).to_csv("results/yearly.csv"); print("\n", (T * 100).round(1).to_string())
print("\n마지막 해 선택 규칙 상위 5개:", [GRID[i] for i in P5[2026][:5]])
yr = D.days.year.values; sc = np.log1p(R5).mean(1) / R5.std(1); nx = [GRID[i] for i in np.argsort(-sc)[:20]]
json.dump(nx, open("results/rules_for_2027.json", "w")); print("2027년용:", nx[:5]); u = [GRID[i] for y in P5 for i in P5[y]]
print("선택 중 SOXS 장중 사용 비율 %.0f%%, SOXS 오버나잇 %.0f%%" % (100*np.mean([g[2][2] > 0 for g in u]), 100*np.mean([g[3][1] == 3 for g in u])))
pd.DataFrame({"wf_0.05": keep[.0005], "wf_0.10": keep[.001], "soxl_bh": bh}).round(6).to_csv("results/daily_returns.csv")
