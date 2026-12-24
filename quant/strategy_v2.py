"""v2 후보 = v1 워크포워드 50% + 돌파·스위칭·오버나잇 결합 전략군(31,104개) 워크포워드 50%. 변동성 캡 0.8, 차입 없음.
같은 날 SOXL/SOXS 가 둘 다 돌파하면 1분봉의 실제 순서대로 체결한다 (일봉 가정의 착시는 daily_bar_illusion.py 참고).
실행: python strategy_v2.py   (격자 계산 약 2~3분, data/v2_grid.npz 에 저장)"""
import itertools, os
import numpy as np, pandas as pd
from numba import njit, prange
from strategy import Data, run, run_grid, walk_forward, vol_cap, stats, yearly, GRID
@njit
def sim3(LO,LH,LL,LC,SO,SH,SL,SC,nb,RL,RS,kL,kS,stL,stS,swap,keepL,keepS,sig,cost,slip,last,r):
    """keepL/keepS: 종가 보유규칙 0 전량청산 1 수익중이면 보유 2 무조건 보유. sig[i]: 15:54까지 정보의 오버나잇 SOXL 신호(1 매수, -1 SOXL 보유 금지)."""
    n=len(nb);pos=0;nt=0
    for i in range(1,n):
        e=1.
        if pos==1:e*=LO[i,0]/LC[i-1,nb[i-1]-1]*(1-cost)
        elif pos==2:e*=SO[i,0]/SC[i-1,nb[i-1]-1]*(1-cost)
        pos=0;tL=LO[i,0]+kL*RL[i];tS=SO[i,0]+kS*RS[i];uL=RL[i]<=0;uS=RS[i]<=0;px=0.;E=0.;sp=0.;m=nb[i];w=False
        for b in range(m):
            hL=(not uL) and b<last and LH[i,b]>=tL;hS=(not uS) and b<last and SH[i,b]>=tS
            if pos!=0:
                if pos==1:O=LO[i,b];Lw=LL[i,b];C=LC[i,b]
                else:O=SO[i,b];Lw=SL[i,b];C=SC[i,b]
                if Lw<=sp:e*=min(sp,O)/px*(1-cost-slip);pos=0;continue
                e*=C/px;px=C
                if swap and ((pos==1 and hS) or (pos==2 and hL)):e*=(1-cost-slip);pos=0
                else:
                    if b==m-6:w=C>E
                    continue
            if hL or hS:
                if hL and hS:hS=SO[i,b]/tS>LO[i,b]/tL;hL=not hS
                if hL:
                    uL=True;E=max(tL,LO[i,b]);C=LC[i,b];sp=E-stL*RL[i];pos=1;Lw=LL[i,b];gap=LO[i,b]>=tL
                else:
                    uS=True;E=max(tS,SO[i,b]);C=SC[i,b];sp=E-stS*RS[i];pos=2;Lw=SL[i,b];gap=SO[i,b]>=tS
                if not swap:uL=True;uS=True
                nt+=1;e*=1-cost-slip
                if C<=sp or (gap and Lw<=sp):e*=sp/E*(1-cost-slip);pos=0
                else:e*=C/E;px=C
                if b==m-6:w=C>E
        if pos==1 and (keepL==0 or (keepL==1 and not w) or sig[i]==-1) and sig[i]!=1:e*=1-cost;pos=0
        elif pos==2 and (keepS==0 or (keepS==1 and not w) or sig[i]==1):e*=1-cost;pos=0
        if pos==0 and sig[i]==1:pos=1;e*=1-cost;nt+=1
        r[i]=e-1
    return nt
@njit(parallel=True)
def gridrun(G,SG,LO,LH,LL,LC,SO,SH,SL,SC,nb,RL,RS,cost,slip,OUT,NT):
    for j in prange(len(G)):
        g=G[j];NT[j]=sim3(LO,LH,LL,LC,SO,SH,SL,SC,nb,RL,RS,g[0],g[1],g[2],g[3],g[4]>0,int(g[5]),int(g[6]),SG[int(g[7])],cost,slip,int(g[8]),OUT[j])

def signals(D):
    """15:54 까지의 봉만 사용. 1 = 종가 SOXL 매수, -1 = SOXL 보유 금지"""
    LO, LH, LL, LC = D.L; I = np.arange(D.n); nb = D.nb; m5 = nb - 6; c55 = LC[I, m5]; cl = LC[I, nb - 1]
    hi = np.array([LH[i, :m5[i] + 1].max() for i in I]); lo = np.array([LL[i, :m5[i] + 1].min() for i in I])
    adr = (pd.Series(LH.max(1) - LL.min(1)) / cl).rolling(20).mean().shift(1).values; x = np.nan_to_num(D.x30)
    with np.errstate(all="ignore"): ibs = np.nan_to_num((c55 - lo) / (hi - lo), nan=.5); r5 = np.nan_to_num((c55 / np.r_[np.zeros(5), cl[:-5]] - 1) / adr)
    base = np.where(x > .2, -1, 0); a, b, c = x < -.2, ibs < .2, r5 < -.2; f = lambda q: np.where(q, 1, base)
    return np.array([np.zeros(D.n, int), f(a), f(b), f(c), f(b | a), f(c | a), f(c | b | a), f((c & (ibs < .4)) | a)]).astype(np.int64)
GRID2 = np.array([g for g in itertools.product([.3, .4, .5, .6], [.4, .5, .6, .7, .9, 99.], [.2, .3, .5, 99.], [.2, .3, .5, 99.], [0, 1], [0, 1, 2], [0, 1], range(8), [390])
                  if not (g[1] > 90 and (g[3] != .2 or g[4] or g[6]))], float)
def grid2(D, G=GRID2, cost=.0005, slip=0.):
    O, T = np.zeros((len(G), D.n)), np.zeros(len(G)); gridrun(np.ascontiguousarray(G), signals(D), *D.L, *D.S, D.nb, D.RL, D.RS, cost, slip, O, T); return O
def walk2(D, O, top=100, cap=.8, start=2012):
    """매년 초, 그 이전 데이터의 평균 로그수익 상위 top 개를 균등 배분"""
    yr = D.days.year.values; X = O * np.minimum(1, cap / np.nan_to_num(D.vol, nan=cap)); pick = {}
    for y in range(start, yr[-1] + 1): p = yr < y; p[:21] = False; pick[y] = np.argsort(-np.log1p(X[:, p]).mean(1))[:top]
    return pick
def apply_picks(D, O, pick, cap=.8, index=None):
    yr = D.days.year.values; X = np.minimum(1, cap / np.nan_to_num(D.vol, nan=cap)); r = np.zeros(D.n)
    for y, k in pick.items(): q = yr == y; k = k if index is None else np.searchsorted(index, k); r[q] = O[k][:, q].mean(0) * X[q]
    return pd.Series(r, D.days)[str(min(pick)):]
if __name__ == "__main__":
    D = Data(); F = "data/v2_grid.npz"
    if os.path.exists(F): O = np.load(F)["O"].astype(float)
    else: O = grid2(D); np.savez(F, O=O.astype("f4"))
    pick = walk2(D, O); idx = np.unique(np.concatenate(list(pick.values()))); w1 = {}
    out = {}
    for nm, c, s in (("편도 0.03%", .0003, 0.), ("편도 0.05%", .0005, 0.), ("편도 0.10%", .001, 0.), ("0.05% + 체결밀림 0.10%", .0005, .001)):
        a = vol_cap(D, walk_forward(D, run_grid(D, cost=c, slip=s))[0]); b = apply_picks(D, grid2(D, GRID2[idx], c, s), pick, index=idx); r = (a + b) / 2; out[nm] = r; st, sb = stats(r), stats(b)
        print(f"{nm:20s} v2 CAGR {st['CAGR']*100:5.1f}% MDD {st['MDD']*100:5.1f}% 샤프 {st['Sharpe']:.2f} | 신규 전략군 단독 {sb['CAGR']*100:5.1f}% {sb['MDD']*100:5.1f}% {sb['Sharpe']:.2f}", flush=True)
    r = out["편도 0.05%"]; r.rename("v2").to_csv("results/v2_daily.csv"); y = yearly(r); y.to_csv("results/v2_yearly.csv"); print((y * 100).round(1).to_string())
    k = pick[2026][:5]; print("2026 상위 규칙 (kL,kS,손절L,손절S,스위칭,보유L,보유S,신호,마감):\n", GRID2[k])
