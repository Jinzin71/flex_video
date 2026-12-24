"""사진과 비슷한 수익률이 나오는 이유: 같은 날 SOXL·SOXS 가 둘 다 돌파선에 닿으면 일봉으로는 순서를 알 수 없다.
같은 규칙에서 그 가정만 바꿔 비교한다. 마지막 줄이 1분봉으로 확인한 실제 순서."""
import numpy as np, pandas as pd
from numba import njit, prange
from strategy import Data
@njit
def yst(ret,yr,R,M):
    for y in range(17):R[y]=1.;M[y]=0.
    pk=1.;cur=-1
    for i in range(1,len(ret)):
        y=yr[i]
        if y!=cur:cur=y;pk=1.
        R[y]*=1+ret[i]
        if R[y]>pk:pk=R[y]
        if R[y]/pk-1<M[y]:M[y]=R[y]/pk-1
    for y in range(17):R[y]-=1
@njit(parallel=True)
def g2(P,LO,LH,LL,LC,SO,SH,SL,SC,TL,yr,OR,OM):
    n=len(LO)
    for j in prange(len(P)):
        kL,kS,both,fw,fl,ia,mode,cost=P[j];r=np.zeros(n);hL=0.;hS=0.;ki=int(round(kL*20));kk=int(round(kS*20))
        for i in range(1,n):
            e=1+hL*(LO[i]/LC[i-1]*(1-cost)-1)+hS*(SO[i]/SC[i-1]*(1-cost)-1)
            hL=0.;hS=0.
            RL=LH[i-1]-LL[i-1];RS=SH[i-1]-SL[i-1]
            if mode==1: RS=RL/LO[i]*SO[i]
            tL=LO[i]+kL*RL;tS=SO[i]+kS*RS;a=LH[i]>=tL and RL>0;b=SH[i]>=tS and RS>0;wL=0.;wS=0.
            if a and b:
                if both==0:wL=1.
                elif both==1:wS=1.
                elif both==3:
                    if LC[i]/tL>SC[i]/tS:wL=1.
                    else:wS=1.
                elif both==7:
                    x=TL[i,ki,0];y=TL[i,kk,1]
                    if x<=y:wL=1.
                    else:wS=1.
                elif both==8:wL=.5;wS=.5
            elif a:wL=1.
            elif b:wS=1.
            gL=LC[i]/tL;gS=SC[i]/tS;v=1.
            if wL+wS>0:
                v=(1-cost)*(wL*gL+wS*gS);qL=fw if gL>1 else fl;qS=fw if gS>1 else fl
                hL=(1-cost)*wL*gL*(1-qL);hS=(1-cost)*wS*gS*(1-qS);v-=(1-cost)*cost*(wL*gL*qL+wS*gS*qS);hL/=v;hS/=v
            elif LH[i]>LL[i] and (LC[i]-LL[i])/(LH[i]-LL[i])<ia: v=1-cost;hL=1.
            r[i]=e*v-1
        yst(r,yr,OR[j],OM[j])

if __name__ == "__main__":
    D = Data(); Ld, Sd = pd.read_parquet("data/SOXL_d.parquet"), pd.read_parquet("data/SOXS_d.parquet"); ix = Ld.index
    A = [d[k].values.astype(float) for d in (Ld, Sd) for k in ("open", "high", "low", "close")]; yr = ix.year.values.astype(np.int64) - 2010
    T = np.full((len(ix), 21, 2), 999, np.int64); loc = ix.get_indexer(D.days)
    for k in range(21):
        for q, (M, R) in enumerate(((D.L, D.RL), (D.S, D.RS))): h = M[1] >= (M[0][:, 0] + k / 20 * R)[:, None]; T[loc, k, q] = np.where(h.any(1), h.argmax(1), 999)
    names = {3: "유리한 쪽 (미래참조)", 4: "그날 건너뜀 (미래참조)", 1: "SOXS 가 먼저", 0: "SOXL 이 먼저", 7: "1분봉 실제 순서"}
    for t, p in (("규칙 A", (.35, .8, 1, 0, .15, 1)), ("규칙 B", (.7, .55, 1, 0, .15, 1))):
        P = np.array([[p[0], p[1], b, *p[2:], .0003] for b in names]); R, M = np.zeros((len(P), 17)), np.zeros((len(P), 17)); g2(P, *A, T, yr, R, M); print(t)
        for i, n in enumerate(names.values()): print(f"  {n:18s} CAGR {((1 + R[i]).prod() ** (1 / 16.8) - 1) * 100:4.0f}%", (R[i] * 100).round().astype(int))
