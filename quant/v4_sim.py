"""v4_core 를 과거 분봉에 그대로 돌려 본다 (매분 시가 = 봇이 1분마다 본 가격이라고 가정한 보수적 조건).
검증 1: ledger 가 tier.tier 와 같은가  2: Day 가 live.account 와 같은가  3: 전체 봇 흐름의 성과"""
import sys, pandas as pd
from v4_core import *
from v4_core import Day
import v4_core as V
from strategy import Data, stats, yearly
from strategy_v2 import signals
from strategy_v4 import crowd4
from live import account, weight
def prep():
    D = Data(); I = np.arange(D.n); P = [x[0] for x in (D.L, D.S)]; d = pd.read_parquet("data/SOXL_d.parquet").close; ix = d.index.get_indexer(D.days); sg = signals(D)
    p57 = P[0][I, D.nb - 3]; px = d.values.copy(); px[ix] = p57 * d.values[ix] / D.cL
    return D, P, d, ix, sg, px
def engine(D, P, d, ix, sg, px, start="2012-01-01", cash0=10000., whole=False, fresh=False, fee=None, slip=None, extra=0.):
    """봇과 같은 순서로 계좌를 굴린다. 실제 체결은 목표수량 차이만큼. extra: 실제 체결밀림 추가분"""
    if fee is not None: V.FEE, V.SLIP = fee, slip
    F, S_ = V.FEE, V.SLIP + extra; w = weight(D.vol); a, xs = crowd(d.values, px, 200, F, S_); cash = cash0; qL = qS = 0.; cs = 0.; xp = 0.; out = []; to = []; i0 = np.searchsorted(D.days, pd.Timestamp(start)); xs = crowd(d.values, px, ix[i0], F, S_)[1] if fresh else xs; fl = np.floor if whole else (lambda z: z)
    for i in range(i0, D.n):
        m = D.nb[i]; L, S = P[0][i], P[1][i]; tv = 0.
        def trade(tL, tS, pL, pS):
            nonlocal cash, qL, qS, tv
            dl, ds = tL - qL, tS - qS
            for dq, p in sorted(((dl, pL), (ds, pS))): cash -= dq * p * (1 + (S_ if dq > 0 else -S_)) + abs(dq) * p * F; tv += abs(dq) * p
            qL, qS = tL, tS
        trade(cs, 0., L[0], S[0]); E = cash + qL * L[0]; day = Day(L[0], S[0], D.RL[i], D.RS[i], E * (1 - xp), w[i])
        for b in range(1, m - 3):
            if day.tick(L[b], S[b]): sh = day.shares(); trade(fl(cs + sh[0]), fl(sh[1]), L[b], S[b])
            if b == m - 6: day.mark(L[b], S[b])
        pL, pS = L[m - 3], S[m - 3]; f = day.finish({k: int(sg[v[2], i]) for k, v in SLOT.items()}, pL, pS); E = cash + qL * pL + qS * pS; xp = xs[ix[i]]; cs = fl(xp * E / pL); tot = fl((xp + (1 - xp) * f) * E * (1 - F - S_) / pL)
        trade(max(tot, cs), 0., pL, pS); out.append(cash + qL * D.cL[i]); to.append(tv / out[-1])
    e = pd.Series(out, D.days[i0:]); return e.pct_change().fillna(e.iloc[0] / cash0 - 1), pd.Series(to, e.index)
if __name__ == "__main__":
    D, P, d, ix, sg, px = prep(); a0, x0 = crowd4(d.values); a1, x1 = crowd(d.values, d.values, 200, slip=0.); print("1) 장부 vs tier: 투자비중 최대차", np.abs(x0 - x1).max(), "일수익 최대차", np.abs(a0 - a1).max())
    fl = lambda M, c: [np.where(np.arange(M.shape[1])[None] == (D.nb - 1)[:, None], c[:, None], M) for _ in range(4)]
    I = np.arange(D.n); Ld, Sd = [P[0]] * 4, [P[1]] * 4; T = [(j, v) for j in range(3) for v in SLOT.values()]; arr = lambda f: np.array([f(t) for t in T])
    r, _, _ = account(*[np.ascontiguousarray(z) for z in fl(P[0], D.cL)], *[np.ascontiguousarray(z) for z in fl(P[1], D.S[3][I, D.nb - 1])], D.nb, D.RL, D.RS, weight(D.vol), np.ascontiguousarray(sg[[t[1][2] for t in T]]), np.array([t[1][:2] for t in T], np.int64), V.FEE, V.SLIP, 1, 3, arr(lambda t: KL[t[0]]), arr(lambda t: KS[t[0]]), np.full(9, 1/9), STL, STS)
    f = lambda nm, z: print(f"{nm:44s} CAGR {stats(z)['CAGR']*100:6.1f} MDD {stats(z)['MDD']*100:5.1f} 샤프 {stats(z)['Sharpe']:.2f} 최악의 날 {z.min()*100:.1f}%", flush=True)
    a, x = crowd(d.values, px, 200); g = lambda z: pd.Series(z, d.index).reindex(D.days).fillna(0); ref = (g(a) + (1 - g(x).shift(1).fillna(0)) * pd.Series(r, D.days))["2012":]
    e, to = engine(D, P, d, ix, sg, px); f("2) 기준식 (1분 간격 가격, numba)", ref); f("   봇 엔진", e); print("   상관", round(float(np.corrcoef(e, ref)[0, 1]), 5), "하루 매매금액/평가액", round(float(to.mean()), 2))
    f("3) 1만 달러·정수 주식", engine(D, P, d, ix, sg, px, "2022-01-01", whole=True)[0]); f("   같은 기간 소수점", e["2022":]); f("   밀림 0.05% 추가 (총 0.10%)", engine(D, P, d, ix, sg, px, extra=.0005)[0]); print((yearly(e) * 100).round(0).astype(int).T.to_string())
