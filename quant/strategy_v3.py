"""v3: 매년 조합을 고르지 않고 432개 규칙에 균등 배분. 엔진·신호는 strategy_v2 와 같다. python strategy_v3.py"""
from strategy_v2 import *
G3 = np.array(list(itertools.product((.3, .4, .5), (.6, .7, .9), (.3, .5), (.3, .5), (0, 1), (1, 2), (0,), (1, 4, 5), (390,))), float)
def v3(D, cost=.0005, slip=0., cap=.8): return vol_cap(D, pd.Series(grid2(D, G3, cost, slip).mean(0), D.days), cap)["2012":]
if __name__ == "__main__":
    D = Data()
    for cap in (.8, 1.2):
        for nm, c, s in (("편도 0.03%", .0003, 0.), ("편도 0.05%", .0005, 0.), ("편도 0.10%", .001, 0.), ("0.05% + 체결밀림 0.10%", .0005, .001)):
            st = stats(v3(D, c, s, cap)); print(f"캡 {cap} {nm:20s} CAGR {st['CAGR']*100:5.1f}% MDD {st['MDD']*100:5.1f}% 샤프 {st['Sharpe']:.2f}", flush=True)
    r = v3(D); r.rename("v3").to_csv("results/v3_daily.csv"); y = yearly(r); y.to_csv("results/v3_yearly.csv"); print((y * 100).round(1).to_string())
