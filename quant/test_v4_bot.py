"""python -m pytest -q test_v4_bot.py   (봇 전체를 가짜 시계·과거 시세·가짜 증권사로 시험. 네트워크 사용 안 함)"""
import json, logging, os, numpy as np, pandas as pd, pytest, requests
import v4_bot, v4_core, v4_sim
from v4_bot import Bot, Halt
from v4_brokers import *
logging.disable(logging.CRITICAL)
D, P, d, ix, sg, px = v4_sim.prep(); full = [pd.DataFrame({k: M[j][np.arange(D.n), D.nb - 1] if k == "close" else (M[1].max(1) if k == "high" else M[2].min(1) if k == "low" else M[0][:, 0]) for j, k in enumerate(("open", "high", "low", "close"))}, D.days) for M in (D.L, D.S)]
class Clk:
    t = pd.Timestamp("2020-01-01", tz="UTC")
    def now(s): return s.t
    def sleep(s, x): s.t += pd.Timedelta(seconds=max(x, .01))
class Feed:
    def __init__(s, c): s.c, s.dead, s.nobars = c, False, False
    def set(s, i): s.i = i; s.op = (D.days[i] + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York").tz_convert("UTC"); s.cl = s.op + pd.Timedelta(minutes=int(D.nb[i]))
    def quote(s, k):
        if s.dead: raise RuntimeError("끊김")
        m = int((s.c.t - s.op).total_seconds() // 60); M = D.L if k == "SOXL" else D.S; return float(M[0][s.i, min(max(m, 0), D.nb[s.i] - 1)]), s.c.t
    def bars(s, k):
        if s.nobars: raise RuntimeError("분봉 없음")
        m = int((s.c.t - s.op).total_seconds() // 60) + 1; M = D.L if k == "SOXL" else D.S; n = min(m, D.nb[s.i]); return pd.DataFrame(dict(zip(("open", "high", "low", "close"), [x[s.i, :n] for x in M])), pd.date_range(s.op, periods=n, freq="min"))
class Rough(PaperBroker):
    """실제 증권사처럼 부분 체결·지연·응답 끊김을 흉내"""
    name = "rough"; mode = "partial"; k = 0
    def submit(s, sym, side, qty, limit):
        s.k += 1
        if s.mode == "lost_dead": raise UnknownOrder("timeout")
        o = super().submit(sym, side, max(1, qty // 2) if s.mode == "partial" and s.k % 2 else qty, limit); r = s.d["orders"][o]; r["open"] = qty - r["filled"]; r.update(sym=sym, side=side, qty=qty)
        if s.mode == "lost" and s.k % 2: raise UnknownOrder("timeout")
        return o
    def recent(s, sym, side, qty): return [o for o, r in s.d["orders"].items() if (r.get("sym"), r.get("side"), r.get("qty")) == (sym, side, qty)]
def make(tmp, broker=PaperBroker, cap=100000.):
    c = Clk(); f = Feed(c); b = broker(f, str(tmp / "acct.json")); cur = [0]; h = lambda: tuple(x.iloc[:cur[0]] for x in full); mk = lambda: Bot(b, f, str(tmp / "bot.json"), cap, c, h); bot = mk(); bot.POLL = 60; return c, f, b, bot, cur, mk
def play(c, f, bot, cur, i): f.set(i); cur[0] = i; c.t = f.op - pd.Timedelta(minutes=20); bot.session(D.days[i], D.days[i - 1], f.op, f.cl)
i0 = int(np.searchsorted(D.days, pd.Timestamp("2025-10-20")))
def test_same_as_backtest(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); n = 45; e = []; j0 = int(np.flatnonzero(D.nb == 210)[-1]) - 30; cap = bot.st["cash"]
    for i in range(j0, j0 + n): play(c, f, bot, cur, i); e.append(bot.st["cash"] + bot.st["pos"]["SOXL"] * D.cL[i]); assert bot.st["pos"]["SOXS"] == 0 and bot.st["cash"] > -1
    assert (D.nb[j0:j0 + n] == 210).any()      # 조기 폐장일 포함
    r = pd.Series(e).pct_change().dropna(); z = v4_sim.engine(D, P, d, ix, sg, px, str(D.days[j0].date()), 100000., whole=True, fresh=True)[0].iloc[1:n]
    print("상관", np.corrcoef(r, z)[0, 1], "누적", e[-1] / cap, (1 + z).prod() * 1.); assert np.corrcoef(r, z)[0, 1] > .995 and abs(np.prod(1 + r) / np.prod(1 + z) - 1) < .02
@pytest.mark.parametrize("mode", ["partial", "lost"])
def test_messy_fills_never_double(tmp_path, mode):
    c, f, b, bot, cur, _ = make(tmp_path, Rough); b.mode = mode
    for i in range(i0, i0 + 6): play(c, f, bot, cur, i); assert b.positions() == {k: v for k, v in bot.st["pos"].items() if v} and bot.st["cash"] > -1
    assert b.k > 10
def test_unknown_order_halts(tmp_path):
    c, f, b, bot, cur, mk = make(tmp_path, Rough); b.mode = "lost_dead"
    with pytest.raises(Halt):
        for i in range(i0, i0 + 6): play(c, f, bot, cur, i)
    assert b.k == 1                                  # 재전송 없음
    with pytest.raises(Halt): play(c, f, mk(), cur, i0 + 7)     # 사람이 풀기 전까지 재개 안 됨
def test_restart_midday(tmp_path):
    A = make(tmp_path / "a" if (tmp_path / "a").mkdir() is None else 0); B = make(tmp_path / "b" if (tmp_path / "b").mkdir() is None else 0)
    class Crash(Exception): pass
    for i in range(i0, i0 + 5):
        play(A[0], A[1], A[3], A[4], i); c, f, b, bot, cur, mk = B; bot = mk(); bot.POLL = 60; sl = c.sleep
        def boom(x):
            sl(x)
            if c.t > f.op + pd.Timedelta(minutes=100): raise Crash
        c.sleep = boom
        with pytest.raises(Crash): play(c, f, bot, cur, i)
        c.sleep = sl; bot = mk(); bot.POLL = 60; bot.session(D.days[i], D.days[i - 1], f.op, f.cl); assert bot.st["day"]["phase"] == "done"
        assert abs(bot.equity(*(f.quote(k)[0] for k in ("SOXL", "SOXS"))) / A[3].equity(*(f.quote(k)[0] for k in ("SOXL", "SOXS"))) - 1) < .01
def test_guards(tmp_path):
    c, f, b, bot, cur, mk = make(tmp_path); play(c, f, bot, cur, i0); b.d["pos"]["SOXL"] = b.d["pos"].get("SOXL", 0) + 7
    with pytest.raises(Halt, match="잔고 불일치"): play(c, f, bot, cur, i0 + 1)
def test_foreign_position_refused(tmp_path):
    json.dump(dict(pos=dict(SOXL=5), orders={}, n=0), open(tmp_path / "acct.json", "w"))
    with pytest.raises(Halt): make(tmp_path)
def test_stale_and_spike_quotes(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); f.set(i0); c.t = f.op; q = f.quote; assert bot.quote("SOXL"); f.quote = lambda k: (q(k)[0], c.t - pd.Timedelta(minutes=3)); assert bot.quote("SOXL") is None
    f.quote = lambda k: (q(k)[0] * 1.5, c.t); assert bot.quote("SOXL") is None; assert bot.quote("SOXL")
def test_no_bars_means_no_new_entries(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); f.nobars = True; play(c, f, bot, cur, i0); assert all(s["side"] == 0 for s in bot.st["day"]["slots"]["slots"])
def test_missed_day_skips_crowd_and_drops_soxs(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); play(c, f, bot, cur, i0); bot.st["pos"]["SOXS"] = 10; b.d["pos"]["SOXS"] = 10; play(c, f, bot, cur, i0 + 2); assert bot.st["pos"]["SOXS"] == 0 and str(D.days[i0 + 1].date()) not in bot.st["px"]
def test_loss_limit_and_stop(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); bot.LOSS = -.5
    with pytest.raises(Halt, match="손실 한도"): play(c, f, bot, cur, i0)
    assert not b.positions(); c, f, b, bot, cur, _ = make(tmp_path / "x" if (tmp_path / "x").mkdir() is None else 0); open(bot.path + ".FLATTEN", "w").close()
    with pytest.raises(Halt, match="FLATTEN"): play(c, f, bot, cur, i0)
# ---- 한국투자증권 연결부: 가짜 서버
class R:
    def __init__(s, j, code=200): s.j, s.status_code, s.headers = j, code, {}
    def json(s): return s.j
    def raise_for_status(s): pass
class Http:
    def __init__(s): s.calls = []; s.orders = []; s.fail = None
    def post(s, u, **k): return R(dict(access_token="t", expires_in=86400))
    def request(s, m, u, headers, timeout, params=None, data=None):
        tr = headers["tr_id"]; body = params or json.loads(data); s.calls.append((m, u, tr, body)); ok = lambda **k: R(dict(rt_cd="0", **k))
        if s.fail and tr[1:] in ("TTT1002U", "TTT1006U", "TTT1001U"): raise requests.Timeout()
        if "ccnl" in u: return ok(output=s.orders)
        if "balance" in u: return ok(output1=[dict(ovrs_pdno="SOXL", ovrs_cblc_qty="12"), dict(ovrs_pdno="AAPL", ovrs_cblc_qty="3")])
        if "psamount" in u: return ok(output=dict(ovrs_ord_psbl_amt="1000.5"))
        if "price" in u: return ok(output=dict(last=str(40 + len(s.calls) / 100), tvol="5"))
        if u.endswith("/order"):
            s.orders.append(dict(odno="0000000077", orgn_odno="", pdno=body["PDNO"], sll_buy_dvsn_cd="02" if tr.endswith("1002U") else "01", ft_ord_qty=body["ORD_QTY"], ft_ccld_qty="3", ft_ccld_unpr3="40.1200", nccs_qty=str(int(body["ORD_QTY"]) - 3), rjct_rson_name="")); return ok(output=dict(ODNO="0000000077"))
        return ok(output={})
@pytest.fixture
def kis(tmp_path, monkeypatch):
    for k, v in dict(KIS_APP_KEY="abcdefgh", KIS_APP_SECRET="s", KIS_ACCOUNT="12345678-01").items(): monkeypatch.setenv(k, v)
    def f(live): b = KisBroker(live, str(tmp_path), Http()); b.gap = 0; return b
    return f
@pytest.mark.parametrize("live,buy,sell,host", [(True, "TTTT1002U", "TTTT1006U", "openapi."), (False, "VTTT1002U", "VTTT1001U", "openapivts.")])
def test_kis_orders(kis, live, buy, sell, host, tmp_path):
    b = kis(live); assert b.submit("SOXL", "buy", 10, 40.123) == "0000000077"; m, u, tr, q = b.http.calls[-1]; assert tr == buy and host in u and q["OVRS_ORD_UNPR"] == "40.12" and q["ORD_QTY"] == "10" and q["OVRS_EXCG_CD"] == "AMEX" and q["SLL_TYPE"] == "" and q["CANO"] == "12345678"
    b.submit("SOXS", "sell", 5, 9.); assert b.http.calls[-1][2] == sell and b.http.calls[-1][3]["SLL_TYPE"] == "00"
    assert b.positions() == dict(SOXL=12) and b.buying_power("SOXL", 40.) == 1000.5 and b.status("77", "SOXL") == dict(found=True, filled=3, avg=40.12, open=7) and b.recent("SOXL", "buy", 10) == ["0000000077"]
    assert oct(os.stat(b.tok_path).st_mode)[-3:] == "600"
def test_kis_timeout_sends_once(kis):
    b = kis(True); b.http.fail = True
    with pytest.raises(UnknownOrder): b.submit("SOXL", "buy", 10, 40.)
    assert len(b.http.calls) == 1
def test_kis_first_quote_is_not_trusted(kis):
    b = kis(True); assert b.quote("SOXL")[1].year == 1970 and b.quote("SOXL")[1].year > 2000
