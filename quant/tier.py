"""배수 티어 눌림매수 (CROWD 사진 규칙 + 채팅 단서). 티어 k 매수액 = 엔진 최대비중 x g^k / 합. 판단은 전일 종가까지, 체결은 당일 종가(LOC)."""
import numpy as np, pandas as pd
from numba import njit, prange
#            n   하한  상한  매수가  매도N 매도k 익절(-9 없음) 개별lot익절
PH = np.array([[5, 0, .33, -.007, 8, 6, .02, 0], [66, 0, .50, -.016, 5, 4, -9, 0], [176, .72, 1, -.009, 0, 0, .073, 1], [62, .25, 1, .04, 19, 12, .024, 0]], float)
TIER = np.array([7, 8, 5, 4], np.int64)
@njit
def feats(c, p):
    n = len(c); R = np.full((4, n), -1.); B = np.zeros((4, n))
    for j in range(4):
        N, sN, sk = int(p[j, 0]), int(p[j, 4]), int(p[j, 5])
        for i in range(N, n):
            s = 0.
            for t in range(i - N, i): s += 1. if c[t] < c[i] else .5 if c[t] == c[i] else 0.
            R[j, i] = s / N
        if sN > 0:
            for i in range(sN, n): B[j, i] = np.sort(c[i - sN:i])[sk - 1]
    return R, B
@njit
def tier(c, R, B, p, K, W, g, H, whole, cost, s0, ret, ex, rebuy=0):
    """H 보유기한(거래일). whole=1: 첫 매수 기준으로 엔진 전체 청산, 0: 티어별"""
    n = len(c); q = np.zeros((4, 12)); b = np.zeros((4, 12)); d = np.zeros((4, 12), np.int64); cnt = np.zeros(4, np.int64); cash = 1.; V = 1.
    for i in range(s0, n):
        for j in range(4):
            sold = False
            if cnt[j]:
                Q = 0.; A = 0.; first = d[j, 0]
                for z in range(cnt[j]): Q += q[j, z]; A += q[j, z] * b[j, z]
                w = 0; av = A / Q
                for z in range(cnt[j]):
                    t = b[j, z] * (1 + p[j, 6]) if p[j, 7] > 0 else max(B[j, i], av * (1 + p[j, 6])) if p[j, 6] > -1 else B[j, i]
                    if c[i] >= t or i - (first if whole[j] else d[j, z]) >= H[j]: cash += q[j, z] * c[i] * (1 - cost); sold = True
                    else: q[j, w] = q[j, z]; b[j, w] = b[j, z]; d[j, w] = d[j, z]; w += 1
                cnt[j] = w
            if (rebuy or not sold) and cnt[j] < K[j] and p[j, 1] <= R[j, i - 1] <= p[j, 2] and c[i] <= c[i - 1] * (1 + p[j, 3]):
                tot = 0.
                for z in range(K[j]): tot += g[j] ** z
                a = min(cash, V * W[j] * g[j] ** cnt[j] / tot)
                if a > 1e-9: z = cnt[j]; q[j, z] = a * (1 - cost) / c[i]; b[j, z] = c[i]; d[j, z] = i; cnt[j] += 1; cash -= a
        v = cash
        for j in range(4):
            for z in range(cnt[j]): v += q[j, z] * c[i]
        ret[i] = v / V - 1; V = v; ex[i] = 1 - cash / v
def sleeve(c, p=PH, W=.25, g=(1.5, 2.), H=(5, 10, 20), cost=.0004, whole=0, K=TIER, s0=200):
    R, B = feats(c, p); a = np.zeros(len(c)); x = a.copy(); m = 0
    for gg in g:
        for h in H: r, e = np.zeros(len(c)), np.zeros(len(c)); tier(c, R, B, p, K, np.full(4, W), np.full(4, float(gg)), np.full(4, h, np.int64), np.full(4, whole, np.int64), cost, s0, r, e); a += r; x += e; m += 1
    return a / m, x / m
