"""실전용 v3 (3분할). 돌파선·손절선은 공통이고 마감 때 행동만 다르다.
  python live.py plan  [--equity 10000] [--open-l 시가 --open-s 시가] [--filter]
  python live.py close --now SOXL현재가 --hi SOXL당일고가 --lo SOXL당일저가 --p1530 15:30가격 [--entry SOXL진입가] --a L|S|- --b L|S|- --c L|S|-
  python live.py backtest"""
import argparse, sys, numpy as np, pandas as pd
from numba import njit
KL, KS, STL, STS, CAP = .4, .7, .5, .3, .8
#        갈아타기, 마감 보유(1 수익중만, 2 항상), 신호(1 급락, 4 급락|IBS<.2, 5 급락|5일하락)
SLOT = {"A": (0, 1, 5), "B": (0, 2, 4), "C": (1, 1, 1)}

@njit
def account(LO, LH, LL, LC, SO, SH, SL, SC, nb, RL, RS, w, sig, slot, cost, slip, first, ex):
    """실계좌형 모의: 매일 시가에 전량 현금화 -> 평가액 x 비중 / 3 을 분할별로 투입, 수량 보유. first: 주문 가능한 첫 분, ex: 마감 주문 체결(0 종가, k>0 마감 k분 전 시가).
    strategy_v2.sim3 와 독립적으로 작성. 반환: 종가 평가 일수익, 편도 거래금액/평가액, 진입 수"""
    n = len(nb); r = np.zeros(n); tv = np.zeros(n); nt = 0; cash = 1.; q = np.zeros(3); V = 1.
    for i in range(1, n):
        m = nb[i]
        for s in range(3):
            if q[s] > 0: a = q[s] * LO[i, 0]; cash += a * (1 - cost); tv[i] += a; q[s] = 0.
        E0 = cash; xb = m - 1 if ex == 0 else m - ex; tL = LO[i, 0] + KL * RL[i]; tS = SO[i, 0] + KS * RS[i]
        for s in range(3):
            swap = slot[s, 0]; keep = slot[s, 1]; sg = sig[s, i]; b0 = E0 * w[i] / 3; money = b0; side = 0; u = 0.; ent = 0.; sp = 0.; dL = RL[i] <= 0; dS = RS[i] <= 0; win = False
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
                    if hL: side = 1; dL = True; p = max(tL, LO[i, b]); sp = p - STL * RL[i]; c = LC[i, b]; bad = LO[i, b] >= tL and LL[i, b] <= sp
                    else: side = 2; dS = True; p = max(tS, SO[i, b]); sp = p - STS * RS[i]; c = SC[i, b]; bad = SO[i, b] >= tS and SL[i, b] <= sp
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
def backtest(D, cost=.0005, slip=0., first=0, ex=0, filt=False, full=False):
    from strategy_v2 import signals
    from crowd import ratio
    sg = signals(D); RS = D.RS
    if filt: q = np.r_[0., np.nan_to_num(ratio(D.cL, 62), nan=0.)[:-1]]; RS = np.where(q < .5, RS, 0.)
    sl = np.array([v[:2] for v in SLOT.values()], np.int64); sig = np.ascontiguousarray(sg[[v[2] for v in SLOT.values()]])
    r, tv, nt = account(*D.L, *D.S, D.nb, D.RL, RS, weight(D.vol), sig, sl, cost, slip, first, ex); r = pd.Series(r, D.days)["2012":]; return (r, pd.Series(tv, D.days)["2012":], nt) if full else r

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
def decide(st, now, hi, lo, p1530, entry, hold):
    """15:55 판단. 반환: 분할별 종가 후 SOXL 보유 여부"""
    x = (now / p1530 - 1) / st["adr"]; ibs = (now - lo) / (hi - lo) if hi > lo else .5; r5 = (now / st["c5"] - 1) / st["adr"]; dn = x < -.2; out = {}
    cond = {1: dn, 4: dn or ibs < .2, 5: dn or r5 < -.2}
    for k, (_, keep, sg) in SLOT.items():
        s = 1 if cond[sg] else -1 if x > .2 else 0; out[k] = s == 1 or (hold[k] == "L" and s != -1 and (keep == 2 or now > (entry or np.inf)))
    return out, dict(x=x, ibs=ibs, r5=r5)
def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["plan", "close", "backtest"]); p.add_argument("--equity", type=float, default=10000); p.add_argument("--filter", action="store_true")
    for a in ("open-l", "open-s", "now", "hi", "lo", "p1530", "entry"): p.add_argument("--" + a, type=float)
    for a in "abc": p.add_argument("--" + a, choices=["L", "S", "-"], default="-")
    a = p.parse_args()
    if a.cmd == "backtest": return report()
    st = state(*daily()); print(f"기준일(마지막 완결 봉): {st['day']}")
    if a.cmd == "plan":
        amt = a.equity * st["w"] / 3; okS = not a.filter or st["pr62"] < .5
        print(f"1) 시가에 보유 SOXL 전량 매도\n2) 투자 비중 {st['w']*100:.0f}% -> 분할 A/B/C 각 ${amt:,.0f}   (SOXL 62일 수익자 비율 {st['pr62']*100:.0f}%)")
        for n, k, R, sl, o, l, ok in (("SOXL", KL, st["RL"], STL, a.open_l, st["last"], True), ("SOXS", KS, st["RS"], STS, a.open_s, st["lastS"], okS)):
            if not ok: print(f"   {n}: 필터로 오늘 매수 안 함"); continue
            if o: t = o + k * R; print(f"   {n}: 역지정 매수 {t:.2f}, 손절 {t - sl * R:.2f} (체결가 - {sl * R:.2f}), 분할당 {int(amt // t)}주")
            else: print(f"   {n}: 매수가 = 시가 + {k * R:.2f}, 손절 = 체결가 - {sl * R:.2f}, 분할당 약 {int(amt // (l + k * R))}주")
        print("3) 먼저 체결된 쪽만 유지. A·B 는 반대쪽 주문 취소, C 는 반대쪽 주문을 남겨 두었다가 체결되면 갈아탄다. 같은 종목 재진입 없음\n4) 15:55 (미 동부) 에 close 명령 실행")
    else:
        for k in ("now", "hi", "lo", "p1530"):
            if getattr(a, k) is None: p.error(f"--{k} 필요")
        if "L" in (a.a, a.b, a.c) and not a.entry: p.error("SOXL 보유 중이면 --entry 필요")
        h = dict(A=a.a, B=a.b, C=a.c); o, i = decide(st, a.now, a.hi, a.lo, a.p1530, a.entry, h); print(f"막판지수 x={i['x']:+.2f}  IBS={i['ibs']:.2f}  5일={i['r5']:+.2f}")
        for k in "ABC": print(f"  {k}: 현재 {h[k]} -> " + (("SOXL 계속 보유" if o[k] else "SOXL 전량 매도") if h[k] == "L" else ("SOXS 매도 후 " if h[k] == "S" else "") + ("SOXL 종가 매수" if o[k] else "현금")))
def report():
    from strategy import Data, stats, yearly
    from strategy_v3 import v3
    D = Data(); f = lambda n, r: print(f"{n:36s} CAGR {stats(r)['CAGR']*100:5.1f}% MDD {stats(r)['MDD']*100:5.1f}% 샤프 {stats(r)['Sharpe']:.2f}", flush=True)
    b = v3(D); f("v3 (432개)", b); r, tv, nt = backtest(D, full=True); f("실전용 (v3 와 같은 체결 가정)", r); print("   v3 와 상관", round(float(np.corrcoef(b, r)[0, 1]), 3), "| 하루 평균 매매금액/평가액", round(float(tv.mean()), 2))
    for n, k in (("9:31부터 주문", dict(first=1)), ("9:31 + 마감주문 15:57", dict(first=1, ex=3)), ("9:35부터 + 15:57", dict(first=5, ex=3)), ("9:31 + 15:57 + 체결밀림 0.05%", dict(first=1, ex=3, slip=.0005)), ("9:31 + 15:57 + 체결밀림 0.10%", dict(first=1, ex=3, slip=.001)), ("9:31 + 15:57 + 편도 0.10%", dict(first=1, ex=3, cost=.001)), ("9:31 + 15:57 + 편도 0.25%", dict(first=1, ex=3, cost=.0025)), ("9:31 + 15:57 + SOXS 필터", dict(first=1, ex=3, filt=True)), ("  위 + 체결밀림 0.05%", dict(first=1, ex=3, filt=True, slip=.0005))): f(n, backtest(D, **k))
    z = backtest(D, first=1, ex=3, slip=.0005); y = yearly(z); y.to_csv("results/live_yearly.csv"); z.rename("live").to_csv("results/live_daily.csv"); print("현실 가정(9:31, 15:57, 밀림 0.05%) 연도별"); print((y * 100).round(0).astype(int).T.to_string())
if __name__ == "__main__": main()
