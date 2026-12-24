"""v4 매매 판단부 (증권사와 무관). 실전 봇과 백테스트가 이 코드를 똑같이 쓴다.
CROWD 쪽: 마감 3분 전 가격으로 판단·체결하고, 장부는 매일 처음부터 다시 계산한다(일봉 + 그날 판단가격 기록만 있으면 복원 가능).
v3 쪽: 9개 슬롯의 장중 상태 기계."""
import json, os, numpy as np
from numba import njit
from tier import PH, TIER, feats
from live import KL, KS, STL, STS, SLOT
FITS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "crowd_fits.json")))
FEE, SLIP = .0004, .0005

@njit
def ledger(c, px, R, B, p, K, W, g, H, whole, rebuy, cost, slip, s0, ret, ex):
    """tier.tier 와 같은 규칙. 단 판단·체결은 px[i] (NaN 이면 그날 거래 없음), 평가는 공식 종가 c[i]."""
    n = len(c); q = np.zeros((4, 12)); b = np.zeros((4, 12)); d = np.zeros((4, 12), np.int64); cnt = np.zeros(4, np.int64); cash = 1.; V = 1.
    for i in range(s0, n):
        x = px[i]
        if x == x:
            E = cash
            for j in range(4):
                for z in range(cnt[j]): E += q[j, z] * c[i - 1]
            for j in range(4):
                sold = False
                if cnt[j]:
                    Q = 0.; A = 0.; first = d[j, 0]
                    for z in range(cnt[j]): Q += q[j, z]; A += q[j, z] * b[j, z]
                    w = 0; av = A / Q
                    for z in range(cnt[j]):
                        t = b[j, z] * (1 + p[j, 6]) if p[j, 7] > 0 else max(B[j, i], av * (1 + p[j, 6])) if p[j, 6] > -1 else B[j, i]
                        if x >= t or i - (first if whole[j] else d[j, z]) >= H[j]: cash += q[j, z] * x * (1 - slip) * (1 - cost); sold = True
                        else: q[j, w] = q[j, z]; b[j, w] = b[j, z]; d[j, w] = d[j, z]; w += 1
                    cnt[j] = w
                if (rebuy or not sold) and cnt[j] < K[j] and p[j, 1] <= R[j, i - 1] <= p[j, 2] and x <= c[i - 1] * (1 + p[j, 3]):
                    tot = 0.
                    for z in range(K[j]): tot += g[j] ** z
                    a = min(cash, E * W[j] * g[j] ** cnt[j] / tot)
                    if a > 1e-9: z = cnt[j]; q[j, z] = a * (1 - cost) / (x * (1 + slip)); b[j, z] = x; d[j, z] = i; cnt[j] += 1; cash -= a
        v = cash
        for j in range(4):
            for z in range(cnt[j]): v += q[j, z] * c[i]
        ret[i] = v / V - 1; V = v; ex[i] = 1 - cash / v

def crowd(c, px, start, cost=FEE, slip=SLIP):
    """종가 c, 판단가격 px, 시작 위치 -> 일수익, 투자비중 배열 (복원본 4개 평균)"""
    c = np.asarray(c, float); px = np.asarray(px, float); R, B = feats(c, PH); a = np.zeros(len(c)); x = a.copy()
    for f in FITS:
        r, e = np.zeros(len(c)), np.zeros(len(c)); ledger(c, px, R, B, PH, TIER, np.array(f["W"]), np.array(f["g"]), np.array(f["H"], np.int64), np.array(f["whole"], np.int64), f["rebuy"], cost, slip, max(start, 200), r, e); a += r; x += e
    return a / len(FITS), x / len(FITS)

class Day:
    """하루치 v3 9슬롯. budget = v3 몫 평가액. 상태는 dict 라 그대로 JSON 저장·복원된다."""
    def __init__(s, openL, openS, RL, RS, budget, w, entries=True):
        s.oL, s.oS, s.RL, s.RS, s.budget = openL, openS, RL, RS, budget; s.slots = []; s.used = budget * w
        for j in range(3):
            for k in "ABC": s.slots.append(dict(id=f"{j+1}{k}", rule=k, j=j, money=budget * w / 9, u=0., side=0, ent=0., sp=0., dL=not entries or RL <= 0, dS=not entries or RS <= 0, win=False))
    def dump(s): return dict(oL=s.oL, oS=s.oS, RL=s.RL, RS=s.RS, budget=s.budget, used=s.used, slots=s.slots)
    @classmethod
    def load(cls, d): s = cls.__new__(cls); s.__dict__.update(d); return s
    def shares(s): return tuple(sum(z["u"] for z in s.slots if z["side"] == k) for k in (1, 2))
    def tick(s, pL, pS):
        """현재가를 보고 가상 체결. 무슨 일이 있었는지 목록으로 반환"""
        ev = []
        for z in s.slots:
            swap = SLOT[z["rule"]][0]; tL = s.oL + KL[z["j"]] * s.RL; tS = s.oS + KS[z["j"]] * s.RS; hL = not z["dL"] and pL >= tL; hS = not z["dS"] and pS >= tS
            if z["side"]:
                p = pL if z["side"] == 1 else pS
                if p <= z["sp"]: s._exit(z, p); ev.append(("stop", z["id"], p)); continue
                if swap and ((z["side"] == 1 and hS) or (z["side"] == 2 and hL)): s._exit(z, p); ev.append(("swap", z["id"], p))
                else: continue
            if hL or hS:
                if hL and hS: hS = pS / tS > pL / tL; hL = not hS
                if hL: z.update(side=1, dL=True, ent=pL, sp=pL - STL * s.RL)
                else: z.update(side=2, dS=True, ent=pS, sp=pS - STS * s.RS)
                if not swap: z["dL"] = z["dS"] = True
                z["u"] = z["money"] * (1 - FEE) / (z["ent"] * (1 + SLIP)); z["money"] = 0.; z["win"] = False; ev.append(("buyL" if hL else "buyS", z["id"], z["ent"]))
        return ev
    def _exit(s, z, p): z["money"] += z["u"] * p * (1 - SLIP) * (1 - FEE); z.update(u=0., side=0)
    def mark(s, pL, pS):
        """마감 5분 전: 수익 중인지 기록"""
        for z in s.slots: z["win"] = bool(z["side"] and (pL if z["side"] == 1 else pS) > z["ent"])
    def finish(s, sig, pL, pS):
        """마감 3분 전: 신호(규칙별 1/0/-1)대로 정리. 반환 = v3 몫 중 밤새 SOXL 로 둘 비율"""
        for z in s.slots:
            g, keep = sig[z["rule"]], SLOT[z["rule"]][1]
            if z["side"] == 2 or (z["side"] == 1 and g != 1 and ((keep == 1 and not z["win"]) or g == -1)): s._exit(z, pL if z["side"] == 1 else pS)
            if z["side"] == 0 and g == 1: z.update(u=z["money"] * (1 - FEE) / (pL * (1 + SLIP)), side=1, money=0., ent=pL)
        inv = sum(z["u"] for z in s.slots if z["side"] == 1) * pL; eq = s.budget - s.used + sum(z["money"] for z in s.slots) + inv
        return inv / eq if eq > 0 else 0.
