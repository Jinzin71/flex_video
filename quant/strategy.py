"""SOXL/SOXS 1분봉 매매 엔진.

하루의 순서
 1) 시가   : 전날 밤 보유분 전량 매도
 2) 장중   : 당일시가 + kL*R (R=전일 고가-저가) 돌파 시 SOXL 전액 매수. 진입가 - sL*R 에 손절. (하루 1회)
             SOXS 는 추세필터가 켜진 날만 같은 방식으로 매수, 종가 청산.
 3) 15:55  : x = (15:30~15:55 SOXL 수익률) / (직전 20일 평균 일중변동폭) 계산
             x < -th -> 종가에 SOXL 매수(보유중이면 유지),  x > +th -> 종가에 SOXL 매도(모드에 따라 SOXS 로 교체)
             그 외 -> 장중 돌파로 산 SOXL 은 다음날 시가까지 보유
"""
import itertools
import numpy as np, pandas as pd
from numba import njit
NB = 390

def _mat(s):
    a = pd.read_parquet(f"data/{s}_m1.parquet")
    p = {k: a.pivot(index="d", columns="b", values=k).reindex(columns=range(NB)) for k in ("open", "high", "low", "close")}
    days = p["close"].index[p["close"].notna().sum(axis=1) >= 15]
    C = p["close"].loc[days]; last = C.notna().values[:, ::-1].argmax(1)
    nb = np.where(last >= 150, 210, NB)                                   # 반일장
    o1 = p["open"].loc[days].bfill(axis=1).values[:, 0]
    Cf = C.ffill(axis=1).values; Cf = np.where(np.isnan(Cf), o1[:, None], Cf)
    pc = np.c_[o1, Cf[:, :-1]]; ok = C.notna().values
    return days, nb, [np.where(ok, p[k].loc[days].values, pc) for k in ("open", "high", "low")] + [Cf]

class Data:
    def __init__(self):
        dL, nL, L = _mat("SOXL"); dS, nS, S = _mat("SOXS")
        self.days = dL.intersection(dS); iL, iS = dL.get_indexer(self.days), dS.get_indexer(self.days)
        self.L = [np.ascontiguousarray(x[iL]) for x in L]; self.S = [np.ascontiguousarray(x[iS]) for x in S]
        self.nb = np.minimum(nL[iL], nS[iS]).astype(np.int64); n = self.n = len(self.days); i = np.arange(n)
        lag = lambda a: np.r_[0.0, a[:-1]]
        rng = lambda M: M[1].max(1) - M[2].min(1)
        self.cL = self.L[3][i, self.nb - 1]; c = pd.Series(self.cL)
        self.RL, self.RS = lag(rng(self.L)), lag(rng(self.S))
        self.x30 = np.nan_to_num((self.L[3][i, self.nb - 6] / self.L[3][i, self.nb - 31] - 1)
                                 / (pd.Series(rng(self.L)) / c).rolling(20).mean().shift(1).values)
        self.dn = {k: (c < c.rolling(k).mean()).shift(1, fill_value=False).values for k in (20, 100)}
        self.vol = (c.pct_change().rolling(20).std().shift(1) * 252 ** .5).values

@njit
def _sim(LO, LH, LL, LC, SO, SH, SL, SC, nb, RL, RS, kL, sL, kS, sS, okS, th, mode, cost, slip):
    n = len(nb); r = np.zeros(n); hold = np.zeros(n); pos = 0; ntr = 0; x = 0.0
    for i in range(1, n):
        e = 1.0
        if pos == 1: e *= LO[i, 0] / LC[i-1, nb[i-1]-1] * (1 - cost)
        elif pos == 2: e *= SO[i, 0] / SC[i-1, nb[i-1]-1] * (1 - cost)
        pos = 0; px = sp = 0.0; useL = RL[i] <= 0; useS = RS[i] <= 0 or not okS[i]
        tL = LO[i, 0] + kL * RL[i]; tS = SO[i, 0] + kS * RS[i]
        for b in range(nb[i]):
            if pos:
                O, Lw, C = (LO[i, b], LL[i, b], LC[i, b]) if pos == 1 else (SO[i, b], SL[i, b], SC[i, b])
                if Lw <= sp: e *= min(sp, O) / px * (1 - cost - slip); pos = 0
                else: e *= C / px; px = C; continue
            hL = not useL and LH[i, b] >= tL
            if hL or (not useS and SH[i, b] >= tS):
                if hL: E = max(tL, LO[i, b]); C = LC[i, b]; sp = E - sL * RL[i]; useL = True; q = 1
                else: E = max(tS, SO[i, b]); C = SC[i, b]; sp = E - sS * RS[i]; useS = True; q = 2
                ntr += 1; e *= 1 - cost - slip
                if C <= sp: e *= sp / E * (1 - cost - slip)
                else: e *= C / E; px = C; pos = q
        if pos == 2: e *= 1 - cost; pos = 0                                  # SOXS 돌파분은 종가 청산
        if mode[i] == 1:
            if pos == 0 and th[i] < 0: e *= 1 - cost; pos = 1; ntr += 1
        elif mode[i] >= 2:
            if pos == 1 and th[i] > 0: e *= 1 - cost; pos = 0
            if pos == 0 and th[i] < 0: e *= 1 - cost; pos = 1; ntr += 1
            elif pos == 0 and th[i] > 0 and mode[i] == 3: e *= 1 - cost; pos = 2; ntr += 1
        r[i] = e - 1; hold[i] = pos
    return r, hold, ntr

def run(D, g, cost=.001, slip=0., full=False):
    kL, sL, (kS, sS, flt), (thr, md) = g
    okS = np.zeros(D.n, bool) if flt == 0 else np.ones(D.n, bool) if flt == 1 else D.dn[flt]
    sig = np.where(D.x30 > thr, 1., np.where(D.x30 < -thr, -1., 0.))
    r, h, nt = _sim(*D.L, *D.S, D.nb, D.RL, D.RS, kL, sL, kS, sS, okS, sig, np.full(D.n, md), cost, slip)
    return (r, h, nt) if full else r

GRID = list(itertools.product((.2, .3, .4, .5, .6), (.3, .5, .8, 99.),
        ((99., 99., 0), (.3, .5, 1), (.5, .5, 1), (.3, .5, 20), (.5, .5, 20), (.3, .5, 100), (.5, .5, 100)),
        ((0, 0), (.1, 1), (.2, 1), (.3, 1), (.1, 2), (.2, 2), (.3, 2), (.1, 3), (.2, 3), (.3, 3))))

def run_grid(D, grid=GRID, cost=.001, slip=0.): return np.array([run(D, g, cost, slip) for g in grid])

def walk_forward(D, R, top=20, start=2012):
    """매년 초, 그 이전 데이터만으로 샤프 상위 top개를 골라 1년간 균등배분."""
    yr = D.days.year.values; out = np.zeros(D.n); picks = {}
    for y in range(start, yr.max() + 1):
        m = yr < y; sc = np.log1p(R[:, m]).mean(1) / R[:, m].std(1); picks[y] = np.argsort(-sc)[:top]
        out[yr == y] = R[picks[y]][:, yr == y].mean(0)
    return pd.Series(out, D.days)[str(start):], picks

def vol_cap(D, r, cap=.8):
    """SOXL 20일 연환산 변동성이 cap 을 넘으면 비례 축소 (레버리지는 쓰지 않음)."""
    return r * pd.Series(np.minimum(1, cap / D.vol), D.days).fillna(1).reindex(r.index)

def stats(r):
    e = (1 + r).cumprod(); y = (r.index[-1] - r.index[0]).days / 365.25
    return dict(CAGR=e.iloc[-1] ** (1 / y) - 1, MDD=(e / e.cummax().clip(lower=1) - 1).min(), Sharpe=r.mean() / r.std() * 252 ** .5)

def yearly(r):
    f = lambda x: pd.Series({"ret": (1 + x).prod() - 1, "mdd": ((1 + x).cumprod() / (1 + x).cumprod().cummax().clip(lower=1) - 1).min()})
    return r.groupby(r.index.year).apply(f).unstack()
