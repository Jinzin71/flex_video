"""CROWD: 사용자가 준 사진의 SOXL LOC 4엔진 규칙 재현. 모든 조건은 전일 종가까지로 판단, 체결은 당일 종가.
사진에서 잘린 부분(분할 횟수, 엔진 비중, 추가 청산 조건)은 K, W 로 가정한다."""
import numpy as np, pandas as pd
from strategy import stats
ENG = [dict(n=5, lo=0., hi=.33, buy=-.007, sN=8, sk=6, tp=.02), dict(n=66, lo=0., hi=.50, buy=-.016, sN=5, sk=4, tp=None),
       dict(n=176, lo=.72, hi=1., buy=-.009, sN=0, sk=0, tp=.073), dict(n=62, lo=.25, hi=1., buy=.04, sN=19, sk=12, tp=.024)]
def ratio(c, n):
    """c[i] 기준: 직전 n일 종가 중 c[i] 보다 낮은 비율(동가 절반)"""
    r = np.full(len(c), np.nan)
    for i in range(n, len(c)): w = c[i - n:i]; r[i] = ((w < c[i]).sum() + .5 * (w == c[i]).sum()) / n
    return r
def engine(c, e, K, cost, maxhold=0):
    """엔진 하나에 자본 1. 반환: 일별 손익(엔진 자본 대비), 종가 직후 투자비중"""
    N = len(c); p = ratio(c, e["n"]); r = np.zeros(N); ex = np.zeros(N); cash = 1.; lots = []; V = 1.
    for i in range(max(e["n"], 20) + 1, N):
        P = c[i - 1]; sold = False
        if lots:
            q = sum(l[0] for l in lots); avg = sum(l[0] * l[1] for l in lots) / q
            base = np.sort(c[i - e["sN"]:i])[e["sk"] - 1] if e["sN"] else None; keep = []
            for l in lots:
                t = l[1] * (1 + e["tp"]) if base is None else max(base, avg * (1 + e["tp"])) if e["tp"] is not None else base
                if c[i] >= t or (maxhold and i - l[2] >= maxhold): cash += l[0] * c[i] * (1 - cost); sold = True
                else: keep.append(l)
            lots = keep
        if not sold and len(lots) < K and e["lo"] <= p[i - 1] <= e["hi"] and c[i] <= P * (1 + e["buy"]):
            a = min(cash, V / K); lots.append((a * (1 - cost) / c[i], c[i], i)); cash -= a
        v = cash + sum(l[0] for l in lots) * c[i]; r[i] = v / V - 1; V = v; ex[i] = 1 - cash / v
    return r, ex
def crowd(c, K=(1, 1, 1, 1), W=(.25,) * 4, cost=.0007, maxhold=0):
    z = [engine(c, e, k, cost, maxhold) for e, k in zip(ENG, K)]; W = np.array(W); return sum(w * a[0] for w, a in zip(W, z)), sum(w * a[1] for w, a in zip(W, z)), z
