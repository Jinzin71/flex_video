"""v4 자동매매 봇. 기본은 모의(paper): 실제 주문이 나가지 않는다.
  python v4_bot.py check   [--broker ...]             연결·잔고·시세 확인 (주문 없음)
  python v4_bot.py run     --capital 10000 [--broker paper|meritz-paper|meritz-live] [--fee 0.04] [--once]
  python v4_bot.py trial   --broker meritz-live        실제 주문 시험: SOXS 1주를 10% 낮은 값에 걸고 바로 취소
  python v4_bot.py status | stop | flatten | adopt     (같은 --broker 지정)
     stop: 포지션을 둔 채 거래 중단 / flatten: 전량 매도 후 중단 / adopt: 실제 잔고를 봇 기록으로 받아들임
paper: 야후 시세 + 내부 모의 / meritz-paper: 메리츠 실시간 시세 + 내부 모의 (주문 안 나감) / meritz-live: 실제 주문
meritz-live 는 환경변수 V4_LIVE_CONFIRM=real-money 도 있어야 실행된다. 자세한 설명은 BOT.md"""
import argparse, json, logging, os, sys, time, numpy as np, pandas as pd
from live import state as day_stats, decide, SLOT
from v4_core import Day, crowd
import v4_core
from v4_brokers import *
log = logging.getLogger("v4"); ET = "America/New_York"; SY = ("SOXL", "SOXS"); T = lambda **k: pd.Timedelta(**k)
def lock_file(f):
    """같은 봇의 이중 실행 방지 (리눅스·맥·윈도우)"""
    if os.name == "nt": import msvcrt; msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else: import fcntl; fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
class Halt(Exception): "사람이 확인해야 하는 상황"
class Clock:
    def now(s): return pd.Timestamp.now("UTC")
    def sleep(s, x): time.sleep(max(0, x))
def history():
    """완결된 일봉 (SOXL, SOXS)"""
    from live import daily
    return daily()

class Bot:
    POLL, BAND, STALE, LOSS = 5, .003, 90, .20     # 시세 간격(초), 지정가 여유, 시세 유효(초), 하루 손실 한도
    def __init__(s, broker, feed, path, capital=None, clock=None, hist=history, fee=None):
        s.b, s.feed, s.path, s.clock, s.hist = broker, feed, path, clock or Clock(), hist; s.new = not os.path.exists(path); s.lastq = {}
        if s.new:
            if not capital: raise SystemExit("처음 실행할 때는 --capital (달러) 이 필요합니다")
            if broker.positions(): raise Halt("계좌에 이미 SOXL/SOXS 가 있습니다. 봇 전용 계좌를 쓰거나 먼저 정리하세요")
            s.st = dict(cash=float(capital), pos=dict(SOXL=0, SOXS=0), crowd=0, xp=0., px={}, start=None, day=None, halted=None, ref=None, eq=float(capital))
        else:
            s.st = json.load(open(path))
            if capital: log.warning("이미 시작한 봇이라 --capital 은 무시합니다 (현재 기록 현금 %.2f)", s.st["cash"])
        if fee is not None: s.st["fee"] = fee
        s.fee = s.st.setdefault("fee", v4_core.FEE)
    def save(s): t = s.path + ".tmp"; json.dump(s.st, open(t, "w"), indent=1); os.replace(t, s.path)
    def halt(s, why): s.st["halted"] = why; s.save(); raise Halt(why)
    # ---- 시세
    def quote(s, sym):
        """오래됐거나 한 번만 튄 가격은 None"""
        try: p, t = s.b.quote(sym)
        except Exception as e: log.warning("%s 시세 실패: %s", sym, e); return None
        if not p > 0 or (s.clock.now() - t).total_seconds() > s.STALE: return None
        old = s.lastq.get(sym); s.lastq[sym] = p
        if old and abs(p / old - 1) > .08: log.warning("%s 가격 급변 %.2f -> %.2f, 다음 시세로 재확인", sym, old, p); return None
        return p
    def equity(s, pL, pS): return s.st["cash"] + s.st["pos"]["SOXL"] * pL + s.st["pos"]["SOXS"] * pS
    # ---- 주문
    def order(s, sym, side, qty, tries=3):
        """지정가(현재가 ± 여유) 주문 -> 확인 -> 남으면 취소 후 재시도. 확인된 체결만 장부에 반영"""
        left = int(qty)
        for _ in range(tries):
            p = s.quote(sym)
            if p is None: s.clock.sleep(2); continue
            lim = round(p * (1 + s.BAND if side == "buy" else 1 - s.BAND), 2)
            try:
                if side == "buy":
                    bp = s.b.buying_power(sym, lim); can = int(min(s.st["cash"], bp) / (lim * (1 + s.fee)))
                    if can < left and bp < s.st["cash"]: log.warning("증권사 주문가능금액 $%.2f 이 봇 기록 현금 $%.2f 보다 적어 %d주만 삽니다", bp, s.st["cash"], can)
                    left = min(left, can)
                if left <= 0: return
                before = set(s.b.recent(sym, side, left)) if s.b.name != "paper" else set()
            except BrokerError as e: log.error("주문 전 조회 실패 %s %s: %s", side, sym, e); s.clock.sleep(2); continue
            try: oid = s.b.submit(sym, side, left, lim)
            except BrokerError as e: log.error("주문 거절 %s %s %d: %s", side, sym, left, e); s.clock.sleep(2); continue
            except UnknownOrder as e:
                log.error("주문 접수 여부 불명: %s", e); new = []
                for _ in range(3):
                    s.clock.sleep(4)
                    try: new = [o for o in s.b.recent(sym, side, left) if o not in before]
                    except BrokerError as x: log.error("주문내역 조회 실패: %s", x)
                    if new: break
                if len(new) != 1: s.halt(f"{side} {sym} {left}주 주문의 접수 여부를 확인하지 못했습니다. 증권사 앱에서 확인하세요")
                oid = new[0]
            r = s._wait(oid, sym, left); sg = 1 if side == "buy" else -1
            if r["filled"]:
                a = r["filled"] * r["avg"]; s.st["cash"] -= sg * a + a * s.fee; s.st["pos"][sym] += sg * r["filled"]; left -= r["filled"]; s.save(); log.info("체결 %s %s %d주 @ %.4f (기준가 %.2f)", side, sym, r["filled"], r["avg"], p)
            if left <= 0: return
        log.error("미체결 %s %s %d주", side, sym, left)
    def _status(s, oid, sym):
        try: return s.b.status(oid, sym)
        except BrokerError as e: log.warning("주문 상태 조회 실패: %s", e); return dict(found=False, filled=0, avg=0., open=None)
    def _wait(s, oid, sym, qty):
        for _ in range(6):
            r = s._status(oid, sym)
            if r["found"] and (r["filled"] >= qty or r["open"] == 0): return r
            s.clock.sleep(1.5)
        try: s.b.cancel(oid, sym, qty - r["filled"])
        except (BrokerError, UnknownOrder) as e: log.warning("취소 응답: %s", e)
        last = None
        for _ in range(6):
            s.clock.sleep(1.5); r = s._status(oid, sym)
            if r["found"] and (r["filled"] >= qty or r["open"] == 0): return r
            last = r
        s.halt(f"주문 {oid} ({sym}) 이 끝났는지 확인하지 못했습니다: {last}")
    def to(s, L, S):
        """목표 수량까지 매도 먼저, 매수 나중"""
        tgt = dict(SOXL=int(L), SOXS=int(S))
        for sym in SY:
            if tgt[sym] < s.st["pos"][sym]: s.order(sym, "sell", s.st["pos"][sym] - tgt[sym], 6)
        for sym in SY:
            if tgt[sym] > s.st["pos"][sym]: s.order(sym, "buy", tgt[sym] - s.st["pos"][sym])
    def reconcile(s):
        p = s.b.positions(); m = {k: p.get(k, 0) for k in SY}
        if m != s.st["pos"]: s.halt(f"잔고 불일치: 봇 기록 {s.st['pos']}, 증권사 {m}. 확인 후 adopt 를 실행하세요")
    def control(s):
        for f in ("STOP", "FLATTEN"):
            q = s.path + "." + f
            if os.path.exists(q):
                os.remove(q)
                if f == "FLATTEN": s.to(0, 0)
                s.halt("사용자 요청: " + f)
    # ---- 하루
    def until(s, t):
        while s.clock.now() < t: s.control(); s.clock.sleep(min(20, max(.2, (t - s.clock.now()).total_seconds())))
    def both(s, limit):
        """두 종목 유효 시세를 얻을 때까지 (limit 까지) 재시도"""
        while True:
            q = [s.quote(k) for k in SY]
            if None not in q: return q
            if s.clock.now() >= limit: return None
            s.clock.sleep(2)
    def session(s, day, prev, op, cl):
        """day/prev: 거래일(naive), op/cl: 개장·폐장 UTC"""
        st = s.st; key = str(day.date())
        if st["halted"]: raise Halt("중단 상태: " + st["halted"])
        if st["day"] and st["day"]["date"] == key and st["day"]["phase"] == "done": log.info("%s 은 이미 끝났습니다", key); return
        if s.clock.now() >= cl - T(minutes=3): log.warning("마감 직전이라 오늘은 거래하지 않습니다"); return
        s.until(op - T(minutes=5)); s.reconcile(); H = s._hist(prev, op); st["start"] = st["start"] or key
        fresh = not st["day"] or st["day"]["date"] != key
        if fresh:
            if H: s._split(H[0])
            s.until(op + T(seconds=8)); s.lastq = {}; q = s.both(op + T(minutes=10))
            if q is None: raise Halt("개장 후 시세를 받지 못했습니다")
            late = s.clock.now() > op + T(minutes=5) ; s.to(min(st["crowd"], st["pos"]["SOXL"]), 0); q = s.both(cl) or q
            st["day"] = dict(date=key, phase="open", E0=s.equity(*q), late=late, slots=None); s.save(); log.info("개장 정리 완료. 평가액 $%.2f, CROWD 몫 %d주", st["day"]["E0"], st["crowd"])
        D = st["day"]
        if D["slots"] is None:
            s.until(op + T(seconds=65)); o = s._opens(op); S_ = day_stats(*H) if H else None; ok = bool(o and S_ and not D["late"])
            if not ok: log.warning("오늘은 장중 신규 매수를 쉽니다 (늦은 시작 또는 데이터 부족)")
            o = o or s.both(cl); d = Day(o[0], o[1], S_["RL"] if S_ else 0., S_["RS"] if S_ else 0., D["E0"] * (1 - st["xp"]), S_["w"] if S_ else 0., ok); D["slots"] = d.dump(); s.save(); log.info("시가 %.2f / %.2f, 전일폭 %.2f / %.2f, 비중 %.0f%%", *o, d.RL, d.RS, 100 * (S_["w"] if S_ else 0))
        d = Day.load(D["slots"])
        while True:
            s.control(); n = s.clock.now()
            if n >= cl - T(minutes=3): break
            q = [s.quote(k) for k in SY]
            if None not in q:
                if s.equity(*q) < D["E0"] * (1 - s.LOSS): s.to(0, 0); s.halt(f"하루 손실 한도 {s.LOSS:.0%} 초과로 전량 매도")
                if n >= cl - T(minutes=5) and D["phase"] == "open": d.mark(*q); D["sig"] = s._signal(H, op, cl, q[0]); D["phase"] = "marked"; D["slots"] = d.dump(); s.save()
                ev = d.tick(*q); want = d.shares()
                if ev: D["slots"] = d.dump(); s.save(); [log.info("신호 %s %s @ %.2f", *e) for e in ev]
                over = s.st["pos"]["SOXS"] > int(want[1]) or s.st["pos"]["SOXL"] > int(st["crowd"] + want[0])
                if ev or over: s.to(int(st["crowd"] + want[0]), int(want[1]))      # over: 팔지 못한 물량은 매번 다시 시도
            s.clock.sleep(min(s.POLL, max(.2, (cl - T(minutes=3) - s.clock.now()).total_seconds())))
        s._close(d, D, H, cl, key)
    def _close(s, d, D, H, cl, key):
        st = s.st; q = s.both(cl - T(seconds=60))
        if q is None: s.halt("마감 시세를 받지 못해 정리하지 못했습니다. 보유 종목을 직접 확인하세요")
        f = d.finish(D.get("sig") or {k: -1 for k in SLOT}, *q); E = s.equity(*q)
        if H is not None:
            c = H[0].close; i0 = int(c.index.searchsorted(pd.Timestamp(st["start"]))); st["px"][key] = q[0] / float(c.iloc[-1]); px = np.array([np.nan] + [c.iloc[i - 1] * st["px"].get(str(c.index[i].date()), np.nan) for i in range(1, len(c))] + [q[0]]); st["xp"] = float(crowd(np.r_[c.values, q[0]], px, i0)[1][-1]); st["crowd"] = int(st["xp"] * E / q[0])
        else: log.error("일봉이 없어 CROWD 는 오늘 그대로 둡니다"); st["xp"] = min(1., st["crowd"] * q[0] / E)
        tot = int((st["xp"] + (1 - st["xp"]) * f) * E * (1 - s.fee - v4_core.SLIP) / q[0]); D["slots"] = d.dump(); s.save()
        if abs(tot - st["pos"]["SOXL"]) * q[0] < .003 * E and st["pos"]["SOXS"] == 0: tot = st["pos"]["SOXL"]
        s.to(max(tot, 0), 0); D["phase"] = "done"; st["ref"] = q[0]; st["eq"] = s.equity(*q); s.save(); log.info("마감 정리 완료. 평가액 $%.2f, SOXL %d주 (CROWD 비중 %.0f%%, v3 야간 %.0f%%)", st["eq"], st["pos"]["SOXL"], 100 * st["xp"], 100 * f); s.clock.sleep(10); s.reconcile()
    def _hist(s, prev, op):
        while True:
            try:
                L, S = s.hist()
                if L.index[-1] == prev and S.index[-1] == prev and len(L) > 300: return L, S
                log.warning("일봉이 아직 %s 까지입니다 (필요 %s)", L.index[-1].date(), prev.date())
            except Exception as e: log.warning("일봉 실패: %s", e)
            if s.clock.now() > op - T(seconds=30): return None
            s.clock.sleep(30)
    def _split(s, L):
        """밤사이 분할·병합이 있었으면 봇 기록 수량을 맞춘다. 정수 비율이 아니면 사람에게 넘긴다"""
        if not s.st["ref"]: return
        r = s.st["ref"] / float(L.close.iloc[-1])
        if .7 < r < 1.4: return
        s.halt(f"SOXL 기준가가 {r:.2f}배 달라졌습니다 (분할·병합 추정). 증권사 수량 확인 후 adopt 를 실행하세요")
    def _bars(s, sym, op):
        try: b = s.feed.bars(sym); return b[b.index >= op]
        except Exception as e: log.warning("%s 분봉 실패: %s", sym, e); return None
    def _opens(s, op):
        for _ in range(10):
            b = [s._bars(k, op) for k in SY]
            if all(x is not None and len(x) and x.index[0] == op for x in b): return [float(x.open.iloc[0]) for x in b]
            s.clock.sleep(10)
    def _signal(s, H, op, cl, now):
        """15:55 신호. 자료가 모자라면 모두 -1 (밤새 v3 보유 안 함)"""
        no = {k: -1 for k in SLOT}
        if H is None: return no
        for _ in range(5):
            b = s._bars("SOXL", op)
            if b is not None:
                b = b[b.index < cl - T(minutes=5)]; a = b[b.index < cl - T(minutes=30)]
                if len(a) and b.index[-1] >= cl - T(minutes=8) and a.index[-1] >= cl - T(minutes=33) and abs(b.close.iloc[-1] / now - 1) < .02:
                    g, i = decide(day_stats(*H), float(b.close.iloc[-1]), float(b.high.max()), float(b.low.min()), float(a.close.iloc[-1])); log.info("마감 신호 %s  x=%.2f IBS=%.2f r5=%.2f", g, i["x"], i["ibs"], i["r5"]); return g
            s.clock.sleep(5)
        log.error("마감 신호 자료가 부족해 v3 야간 보유를 쉽니다"); return no

def trial(b, wait=2.):
    """실계좌로 주문·조회·취소 응답을 확인한다. 체결되지 않을 가격이라 정상이면 돈이 들지 않는다"""
    p, t = b.quote("SOXS"); age = (pd.Timestamp.now("UTC") - t).total_seconds()
    if age > 90: raise SystemExit(f"시세가 {age:.0f}초 전 것입니다. 미국 정규장 중에 실행하세요")
    lim = round(p * .9, 2); print(f"SOXS 현재가 {p:.2f}, 1주 매수를 {lim:.2f} 에 접수합니다"); oid = b.submit("SOXS", "buy", 1, lim); print("접수 번호", oid); time.sleep(wait); r = b.status(oid, "SOXS"); print("접수 후:", r); ok = r["found"] and r["open"] == 1 and not r["filled"]
    if not r["filled"]: b.cancel(oid, "SOXS", 1); time.sleep(wait); r = b.status(oid, "SOXS"); print("취소 후:", r)
    ok = ok and r["found"] and r["open"] == 0 and not r["filled"]; print("정상: 주문, 조회, 취소가 예상대로 동작합니다" if ok else "예상과 다릅니다. 메리츠 앱에서 주문을 직접 확인하고 봇을 실행하지 마세요"); return ok

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("cmd", choices=["check", "run", "status", "stop", "flatten", "adopt", "trial"]); p.add_argument("--broker", choices=["paper", "meritz-paper", "meritz-live"], default="paper"); p.add_argument("--capital", type=float); p.add_argument("--once", action="store_true", help="하루만 실행"); p.add_argument("--fee", type=float, help="편도 수수료 %% (기본 0.04)"); p.add_argument("--confirm-warnings", action="store_true", help="증권사 주문 경고(금액 등)를 자동으로 확인하고 접수"); a = p.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs("data", exist_ok=True); path = f"data/bot_{a.broker}.json"; logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(f"data/bot_{a.broker}.log", encoding="utf-8")])
    if a.cmd == "status": print(open(path).read() if os.path.exists(path) else "아직 시작하지 않았습니다"); return
    if a.cmd == "stop": open(path + ".STOP", "w").close(); print("중단 요청을 남겼습니다. 포지션은 그대로 둡니다."); return
    lock = open(path + ".lock", "w")
    try: lock_file(lock)
    except OSError:
        if a.cmd == "flatten": open(path + ".FLATTEN", "w").close(); print("실행 중인 봇에 전량 매도를 요청했습니다."); return
        raise SystemExit("같은 봇이 이미 실행 중입니다")
    if a.broker == "meritz-live" and a.cmd in ("run", "flatten", "trial") and os.environ.get("V4_LIVE_CONFIRM") != "real-money": raise SystemExit("실제 돈으로 주문합니다. 이해했다면 V4_LIVE_CONFIRM=real-money 를 설정하세요")
    if a.fee is not None and not 0 <= a.fee < 1: raise SystemExit("--fee 는 퍼센트입니다. 예: 0.04")
    feed = YahooFeed(); m = MeritzBroker(confirm=a.confirm_warnings) if a.broker != "paper" else None; b = m if a.broker == "meritz-live" else PaperBroker(m or feed, f"data/bot_{a.broker}_account.json")
    if a.cmd == "trial":
        if a.broker != "meritz-live": raise SystemExit("trial 은 --broker meritz-live 에서만 씁니다")
        trial(b); return
    if a.cmd == "check":
        for k in SY: q, t = b.quote(k); y, ty = feed.quote(k); print(f"{k}: {b.name} {q:.2f} ({t.tz_convert(ET):%m-%d %H:%M:%S}, {(pd.Timestamp.now('UTC') - t).total_seconds():.0f}초 전), 야후 {y:.2f} ({ty.tz_convert(ET):%m-%d %H:%M:%S}), 차이 {abs(q/y-1):.2%}")
        z = m or b; print("보유:", z.positions() or "없음", "| 주문가능 $", z.buying_power("SOXL", q)); L, S = history(); print("일봉 마지막:", L.index[-1].date(), day_stats(L, S)); return
    try:
        bot = Bot(b, feed, path, a.capital, fee=None if a.fee is None else a.fee / 100)
        if a.cmd == "adopt":
            m = b.positions(); bot.st["pos"] = {k: m.get(k, 0) for k in SY}; bot.st["crowd"] = min(bot.st["crowd"], bot.st["pos"]["SOXL"]); bot.st["halted"] = None; bot.st["ref"] = None
            if a.capital: bot.st["cash"] = a.capital
            bot.save(); print("증권사 잔고를 받아들이고 중단을 풀었습니다:", bot.st["pos"], "기록 현금", bot.st["cash"], "(다르면 adopt --capital 현금액)"); return
        if a.cmd == "flatten": bot.reconcile(); bot.lastq = {}; bot.to(0, 0); bot.halt("사용자 요청: FLATTEN")
        import exchange_calendars as xc
        cal = xc.get_calendar("XNYS"); bot.save()
        while True:
            now = pd.Timestamp.now("UTC"); d = next(x for x in cal.sessions_in_range(now.tz_convert(ET).tz_localize(None).normalize(), now.tz_localize(None).normalize() + T(days=10)) if cal.session_close(x) > now + T(minutes=3)); log.info("[%s] 다음 거래일 %s (개장 %s)", a.broker, d.date(), cal.session_open(d).tz_convert(ET)); bot.session(d, cal.previous_session(d), cal.session_open(d), cal.session_close(d))
            if a.once: return
            bot.until(cal.session_close(d) + T(minutes=5))
    except Halt as e: log.critical("중단: %s", e); sys.exit(2)
if __name__ == "__main__": main()
