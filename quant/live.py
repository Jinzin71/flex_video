"""실전용 v3 (가격 3단계 x 마감규칙 3종 = 9분할). 단계별 매수가 = 시가 + 가중치 x 전일폭.
  python live.py plan  [--equity 10000] [--open-l 시가 --open-s 시가] [--filter]
  python live.py close --now SOXL현재가 --hi SOXL당일고가 --lo SOXL당일저가 --p1530 15:30가격 --ab 상태 --c 상태
      상태 = 1,2,3단계를 쉼표로. L@진입가 / S / -   예: --ab L@40.5,L@41,- --c L@40.5,S,-
  python live.py backtest"""
import argparse, sys, numpy as np, pandas as pd
from numba import njit
KL, KS, STL, STS, CAP = (.3, .4, .5), (.6, .7, .9), .5, .3, .8
#        갈아타기, 마감 보유(1 수익중만, 2 항상), 신호(1 급락, 4 급락|IBS<.2, 5 급락|5일하락)
SLOT = {"A": (0, 1, 5), "B": (0, 2, 4), "C": (1, 1, 1)}

@njit
def account(LO, LH, LL, LC, SO, SH, SL, SC, nb, RL, RS, w, sig, slot, cost, slip, first, ex, kl, ks, wt, stl, sts):
    """실계좌형 모의: 매일 시가에 전량 현금화 -> 평가액 x 비중 / 3 을 분할별로 투입, 수량 보유. first: 주문 가능한 첫 분, ex: 마감 주문 체결(0 종가, k>0 마감 k분 전 시가).
    strategy_v2.sim3 와 독립적으로 작성. 반환: 종가 평가 일수익, 편도 거래금액/평가액, 진입 수"""
    n = len(nb); r = np.zeros(n); tv = np.zeros(n); nt = 0; cash = 1.; Q = len(slot); q = np.zeros(Q); V = 1.
    for i in range(1, n):
        m = nb[i]
        for s in range(Q):
            if q[s] > 0: a = q[s] * LO[i, 0]; cash += a * (1 - cost); tv[i] += a; q[s] = 0.
        E0 = cash; xb = m - 1 if ex == 0 else m - ex
        for s in range(Q):
            swap = slot[s, 0]; keep = slot[s, 1]; sg = sig[s, i]; b0 = E0 * w[i] * wt[s]; money = b0; tL = LO[i, 0] + kl[s] * RL[i]; tS = SO[i, 0] + ks[s] * RS[i]; side = 0; u = 0.; ent = 0.; sp = 0.; dL = RL[i] <= 0; dS = RS[i] <= 0; win = False
            last = m if ex == 0 else m - ex
            for b in range(first, last):
                hL = (not dL) and LH[i, b] >= tL; hS = (not dS) and SH[i, b] >= tS
                if side != 0:
                    o, l, c = (LO[i, b], LL[i, b], LC[i, b]) if side == 1 else (SO[i, b], SL[i, b], SC[i, b])
                    if l <= sp: a = u * min(sp, o) * (1 - slip); money = a * (1 - cost); tv[i] += a; side = 0; continue
                    if swap == 1 and ((side == 1 and hS) or (side == 2 and hL)): a = u * c * (1 - slip); money = a * (1 - cost); tv[i] += a; side = 0
                    else:
                        if b == m - 6: win = c > ent
                        continue
                if hL or hS:
                    if hL and hS: hS = SO[i, b] / tS > LO[i, b] / tL; hL = not hS
                    if hL: side = 1; dL = True; p = max(tL, LO[i, b]); sp = p - stl * RL[i]; c = LC[i, b]; bad = LO[i, b] >= tL and LL[i, b] <= sp
                    else: side = 2; dS = True; p = max(tS, SO[i, b]); sp = p - sts * RS[i]; c = SC[i, b]; bad = SO[i, b] >= tS and SL[i, b] <= sp
                    if swap == 0: dL = True; dS = True
                    ent = p; u = money * (1 - cost) / (p * (1 + slip)); tv[i] += money; money = 0.; nt += 1
                    if c <= sp or bad: a = u * sp * (1 - slip); money = a * (1 - cost); tv[i] += a; side = 0
                    if b == m - 6: win = c > ent
            pL = LC[i, xb] if ex == 0 else LO[i, xb]; pS = SC[i, xb] if ex == 0 else SO[i, xb]
            if side == 2 or (side == 1 and sg != 1 and ((keep == 1 and not win) or sg == -1)): a = u * (pL if side == 1 else pS); money = a * (1 - cost); tv[i] += a; side = 0
            if side == 0 and sg == 1: u = money * (1 - cost) / pL; tv[i] += money; money = 0.; side = 1; nt += 1
            cash += money - b0
            if side == 1: q[s] = u
        v = cash + q.sum() * LC[i, m - 1]; r[i] = v / V - 1; tv[i] /= V; V = v
    return r, tv, nt

def weight(vol): return np.minimum(1, CAP / np.nan_to_num(vol, nan=CAP))
def backtest(D, cost=.0004, slip=0., first=0, ex=0, filt=False, full=False, kl=KL, ks=KS):
    from strategy_v2 import signals
    from crowd import ratio
    sg = signals(D); RS = D.RS
    if filt: q = np.r_[0., np.nan_to_num(ratio(D.cL, 62), nan=0.)[:-1]]; RS = np.where(q < .5, RS, 0.)
    T = [(a, b, v) for a, b in zip(kl, ks) for v in SLOT.values()]; sl = np.array([t[2][:2] for t in T], np.int64); sig = np.ascontiguousarray(sg[[t[2][2] for t in T]])
    r, tv, nt = account(*D.L, *D.S, D.nb, D.RL, RS, weight(D.vol), sig, sl, cost, slip, first, ex, np.array([t[0] for t in T]), np.array([t[1] for t in T]), np.full(len(T), 1 / len(T)), STL, STS); r = pd.Series(r, D.days)["2012":]; return (r, pd.Series(tv, D.days)["2012":], nt) if full else r

def daily():
    """완결된 일봉만 (장중이면 오늘 봉 제외)"""
    from fetch_data import yahoo
    now = pd.Timestamp.now("America/New_York"); out = []
    for s in ("SOXL", "SOXS"): yahoo(s); d = pd.read_parquet(f"data/{s}_d.parquet"); out.append(d[d.index < now.tz_localize(None).normalize()] if now.hour < 17 else d)
    assert out[0].index[-1] == out[1].index[-1]; return out
def state(L, S):
    c = L.close; rng = L.high - L.low
    return dict(day=c.index[-1].date(), RL=float(rng.iloc[-1]), RS=float(S.high.iloc[-1] - S.low.iloc[-1]), adr=float((rng / c).iloc[-20:].mean()), c5=float(c.iloc[-5]),
                w=float(weight(c.pct_change().iloc[-20:].std() * 252 ** .5)), pr62=float(((c.iloc[-63:-1] < c.iloc[-1]).mean() + .5 * (c.iloc[-63:-1] == c.iloc[-1]).mean())), last=float(c.iloc[-1]), lastS=float(S.close.iloc[-1]))
def decide(st, now, hi, lo, p1530):
    """15:55 신호. 분할 규칙별 1 = SOXL 매수·보유, -1 = 매도, 0 = 보유규칙대로"""
    x = (now / p1530 - 1) / st["adr"]; ibs = (now - lo) / (hi - lo) if hi > lo else .5; r5 = (now / st["c5"] - 1) / st["adr"]; dn = x < -.2
    cond = {1: dn, 4: dn or ibs < .2, 5: dn or r5 < -.2}
    return {k: 1 if cond[v[2]] else -1 if x > .2 else 0 for k, v in SLOT.items()}, dict(x=x, ibs=ibs, r5=r5)
def stay(k, sg, held, now, entry): return sg == 1 or (held == "L" and sg != -1 and (SLOT[k][1] == 2 or now > entry))
def parse(t):
    out = []
    for z in t.split(","):
        h, _, e = z.strip().upper().partition("@")
        if h not in ("L", "S", "-") or (h == "L" and not e): raise SystemExit(f"상태 형식 오류: {z!r} (L@진입가, S, - 중 하나)")
        out.append((h, float(e) if e else np.inf))
    if len(out) != 3: raise SystemExit("상태는 1,2,3단계 세 개를 쉼표로 적으세요")
    return out
def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["plan", "close", "backtest"]); p.add_argument("--equity", type=float, default=10000); p.add_argument("--filter", action="store_true")
    for a in ("open-l", "open-s", "now", "hi", "lo", "p1530"): p.add_argument("--" + a, type=float)
    p.add_argument("--ab", default="-,-,-"); p.add_argument("--c", default="-,-,-")
    a = p.parse_args()
    if a.cmd == "backtest": return report()
    st = state(*daily()); print(f"기준일(마지막 완결 봉): {st['day']}")
    if a.cmd == "plan":
        amt = a.equity * st["w"] / 9; okS = not a.filter or st["pr62"] < .5
        print(f"1) 시가에 보유 SOXL 전량 매도\n2) 투자 비중 {st['w']*100:.0f}% -> 9분할, 분할당 ${amt:,.0f}   (SOXL 62일 수익자 비율 {st['pr62']*100:.0f}%)")
        for n, K, R, sl, o, l, ok in (("SOXL", KL, st["RL"], STL, a.open_l, st["last"], True), ("SOXS", KS, st["RS"], STS, a.open_s, st["lastS"], okS)):
            if not ok: print(f"   {n}: 필터로 오늘 매수 안 함"); continue
            for j, k in enumerate(K):
                t = (o or l) + k * R; q = int(amt // t); print(f"   {n} {j+1}단계: " + (f"역지정 매수 {t:.2f}, 손절 {t - sl * R:.2f}" if o else f"매수가 = 시가 + {k * R:.2f}, 손절 = 체결가 - {sl * R:.2f}") + f", {'' if o else '약 '}{3 * q}주 (A·B {2 * q} + C {q})")
        print("3) 같은 번호의 SOXL·SOXS 단계가 한 쌍. 한쪽이 체결되면 A·B 몫의 반대쪽 주문은 취소, C 몫은 남겨 두었다가 체결되면 갈아탄다. 같은 종목 재진입 없음\n4) 15:55 (미 동부) 미체결 매수 취소 후 close 명령 실행")
    else:
        for k in ("now", "hi", "lo", "p1530"):
            if getattr(a, k) is None: p.error(f"--{k} 필요")
        g, i = decide(st, a.now, a.hi, a.lo, a.p1530); print(f"막판지수 x={i['x']:+.2f}  IBS={i['ibs']:.2f}  5일={i['r5']:+.2f}"); H = dict(A=parse(a.ab), B=parse(a.ab), C=parse(a.c))
        for j in range(3):
            for k in "ABC":
                h, e = H[k][j]; o = stay(k, g[k], h, a.now, e); print(f"  {j+1}단계 {k}: " + (("SOXL 계속 보유" if o else "SOXL 전량 매도") if h == "L" else ("SOXS 전량 매도 후 " if h == "S" else "") + ("SOXL 매수" if o else "현금")))
def report():
    from strategy import Data, stats, yearly
    from strategy_v3 import v3
    D = Data(); f = lambda n, r: print(f"{n:36s} CAGR {stats(r)['CAGR']*100:5.1f}% MDD {stats(r)['MDD']*100:5.1f}% 샤프 {stats(r)['Sharpe']:.2f}", flush=True)
    b = v3(D, .0004); f("v3 (432개)", b); r, tv, nt = backtest(D, full=True); f("실전용 (v3 와 같은 체결 가정)", r); print("   v3 와 상관", round(float(np.corrcoef(b, r)[0, 1]), 3), "| 하루 평균 매매금액/평가액", round(float(tv.mean()), 2))
    for n, k in (("9:31부터 주문", dict(first=1)), ("9:31 + 마감주문 15:57", dict(first=1, ex=3)), ("9:35부터 + 15:57", dict(first=5, ex=3)), ("9:31 + 15:57 + 체결밀림 0.05%", dict(first=1, ex=3, slip=.0005)), ("9:31 + 15:57 + 체결밀림 0.10%", dict(first=1, ex=3, slip=.001)), ("9:31 + 15:57 + 밀림 0.05% + 편도 0.07%", dict(first=1, ex=3, slip=.0005, cost=.0007)), ("이전 버전(한 가격) 9:31+15:57+밀림 0.05%", dict(first=1, ex=3, slip=.0005, kl=(.4,), ks=(.7,))), ("9:31 + 15:57 + 편도 0.10%", dict(first=1, ex=3, cost=.001)), ("9:31 + 15:57 + 편도 0.25%", dict(first=1, ex=3, cost=.0025)), ("9:31 + 15:57 + SOXS 필터", dict(first=1, ex=3, filt=True)), ("  위 + 체결밀림 0.05%", dict(first=1, ex=3, filt=True, slip=.0005))): f(n, backtest(D, **k))
    z = backtest(D, first=1, ex=3, slip=.0005); y = yearly(z); y.to_csv("results/live_yearly.csv"); z.rename("live").to_csv("results/live_daily.csv"); print("현실 가정(9:31, 15:57, 밀림 0.05%) 연도별"); print((y * 100).round(0).astype(int).T.to_string())
if __name__ == "__main__": main()
