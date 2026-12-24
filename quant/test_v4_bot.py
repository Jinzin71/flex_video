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
def test_broker_errors_do_not_crash_or_duplicate(tmp_path):
    """상태·잔고 조회가 가끔 실패해도 봇이 죽지 않고 장부가 맞아야 한다"""
    c, f, b, bot, cur, _ = make(tmp_path, Rough); b.mode = ""; n = [0]
    def flaky(g):
        def h(*a):
            n[0] += 1
            if n[0] % 3 == 0: raise BrokerError("일시 오류")
            return g(*a)
        return h
    b.status, b.buying_power, b.recent = flaky(b.status), flaky(b.buying_power), flaky(b.recent)
    for i in range(i0, i0 + 6): play(c, f, bot, cur, i); assert b.positions() == {k: v for k, v in bot.st["pos"].items() if v}
    assert n[0] > 30
def test_fee_option(tmp_path):
    c, f, b, bot, cur, _ = make(tmp_path); assert bot.fee == v4_core.FEE; f.set(i0); c.t = f.op; bot.save(); x = Bot(b, f, bot.path, None, c, fee=.0001); p = f.quote("SOXL")[0] * 1.0005; x.order("SOXL", "buy", 10); assert abs(100000 - x.st["cash"] - 10 * p * 1.0001) < 1e-6
    x.save(); assert Bot(b, f, bot.path, None, c).fee == .0001
# ---- 메리츠증권 연결부: 공식 명세의 응답 형식을 흉내 낸 가짜 서버
class R:
    def __init__(s, j, code=200): s.j, s.status_code = j, code
    def json(s):
        if s.j is None: raise ValueError
        return s.j
class Http:
    def __init__(s): s.calls = []; s.orders = []; s.fail = []; s.tokens = 0; s.fill = 0; s.hour = "100000"; s.n = 700
    def post(s, u, data, timeout): assert data["grant_type"] == "client_credentials" and data["scope"] == "login"; s.tokens += 1; return R(dict(access_token=f"t{s.tokens}", token_type="Bearer", expires_in=43200))
    def request(s, m, u, headers, timeout, params=None, json=None):
        path = u.split(":9443")[1]; q = params or json or {}; s.calls.append((m, path, q, headers)); assert len(headers["mac_address"]) == 12 and headers["authorization"].startswith("Bearer t")
        if s.fail:
            e = s.fail.pop(0)
            if isinstance(e, Exception): raise e
            if e is not None: return e
        if path.endswith("/ticks"): assert q == dict(mrkt_div_code="OV", mrkt_cls_code="AX", iscd=q["iscd"], dely_rltm_cls_code="0"); return R(dict(rsp_cd="0000", tr_cont="1", tr_cont_key="k", data=[dict(hour=s.hour, prpr="40.1200"), dict(hour="093001", prpr="39.0000")]))
        if path.endswith("/holdings"):
            h = lambda k, n, c="1": dict(ovrs_stck_symb_iscd=k, rmnd_dqty=n, rmnd_clcd=c)
            if q.get("tr_cont") == "1": assert q["tr_cont_key"] == "KEY   "; return R(dict(rsp_cd="5766", data=[h("SOXL", "12.0000000000"), h("SOXL", "0.5000000000", "2")]))
            return R(dict(rsp_cd="5762", tr_cont="1", tr_cont_key="KEY   ", data=[h("AAPL", "3.0000000000")]))
        if path.endswith("/estimate"): return R(dict(rsp_cd="5766", tr_cont="0", data=[dict(crcd="HKD", oder_crnc_oder_able_camt="9"), dict(crcd="USD", oder_crnc_oder_able_camt="1000.5000")]))
        if path.endswith("/today"): return R(dict(rsp_cd="5766" if s.orders else "5820", tr_cont="0", data=s.orders))
        s.n += 1
        if path.endswith("/cancel"):
            o = next(o for o in s.orders if o["oder_no"] == q["orgl_oder_no"]); o["cncl_cnfr_qty"] = q["odqt"]; o["ncnt_qty"] = 0; s.orders.append(dict(o, oder_no=s.n, orgl_oder_no=o["oder_no"], oder_rctf_cncl_cls_code="2")); return R(dict(rsp_cd="0001", data=dict(oder_no=s.n, warn_cls_code="0", warn_msg="")))
        f = min(s.fill, q["odqt"]); s.orders.append(dict(oder_no=s.n, orgl_oder_no=0, ovrs_stck_symb_iscd=q["ovrs_stck_symb_iscd"], seln_byov_clcd="2" if path.endswith("/buy") else "1", odqt=q["odqt"], cntg_qty=f, cntg_crnc_prc="40.10000000" if f else "0.00000000", ncnt_qty=q["odqt"] - f, cncl_cnfr_qty=0, oder_rctf_cncl_cls_code="0", ovrs_stck_oder_stat_cls_code="0", ovrs_stck_rfus_reas="")); return R(dict(rsp_cd="0001", rsp_msg="주문이 완료되었습니다.", tr_cont="0", data=dict(oder_no=s.n, warn_cls_code="0", warn_msg="")))
@pytest.fixture
def mz(tmp_path, monkeypatch):
    for k, v in dict(MERITZ_APP_KEY="appkey-1", MERITZ_APP_SECRET="s", MERITZ_MAC="a1:b2:c3:d4:e5:f6").items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr("v4_brokers.time.sleep", lambda x: None); b = MeritzBroker(str(tmp_path), Http()); b.now = lambda: pd.Timestamp("2026-12-22 10:00:20", tz="America/New_York"); return b
E_ = lambda c, code=500: R(dict(rsp_cd=c, rsp_msg="오류", rsp_sub_msg="상세"), code)
def test_mz_order_flow(mz):
    mz.http.fill = 3; o = mz.submit("SOXL", "buy", 10, 40.126); m, u, q, h = mz.http.calls[-1]; assert (m, u) == ("POST", "/trading/v1/overseas/orders/buy") and h["mac_address"] == "A1B2C3D4E5F6"
    assert q == dict(ovrs_stck_symb_iscd="SOXL", ovrs_exch_vndr_idno="0066", oder_cls_code="01", oder_cond_cls_code="0", odqt=10, ovrs_stck_oder_prc="40.13") and type(q["odqt"]) is int
    assert mz.status(o, "SOXL") == dict(found=True, filled=3, avg=40.1, open=7) and mz.recent("SOXL", "buy", 10) == [o] and mz.recent("SOXL", "sell", 10) == [] and not mz.status("999", "SOXL")["found"]
    mz.cancel(o, "SOXL", 7); assert mz.http.calls[-1][2] == dict(oder_date="20261222", orgl_oder_no=int(o), oder_cls_code="01", odqt=7); assert mz.status(o, "SOXL") == dict(found=True, filled=3, avg=40.1, open=0) and mz.recent("SOXL", "buy", 10) == [o]
    mz.submit("SOXS", "sell", 5, 9.); assert mz.http.calls[-1][1].endswith("/sell"); assert mz.positions() == dict(SOXL=12) and mz.buying_power("SOXL", 40.) == 1000.5
def test_mz_unfinished_order_is_not_called_done(mz):
    o = mz.submit("SOXL", "buy", 10, 40.); mz.http.orders[0]["ncnt_qty"] = 0; assert mz.status(o, "SOXL")["open"] == 10; mz.http.orders[0].update(ovrs_stck_oder_stat_cls_code="1", ovrs_stck_rfus_reas="거부"); assert mz.status(o, "SOXL")["open"] == 0
@pytest.mark.parametrize("bad,exc", [(requests.Timeout(), UnknownOrder), (R(None, 502), UnknownOrder), (E_("EGW00002"), UnknownOrder), (R(dict(rsp_cd="0001", data={})), UnknownOrder), (E_("6207"), BrokerError), (E_("EGW00200"), BrokerError), (E_("EGW00123"), BrokerError), (R(dict(rsp_cd="0001", data=dict(oder_no=5, warn_cls_code="1", warn_msg="금액 경고"))), BrokerError)])
def test_mz_order_sent_once(mz, bad, exc):
    mz.http.fail = [bad]
    with pytest.raises(exc): mz.submit("SOXL", "buy", 10, 40.)
    assert len(mz.http.calls) == 1
def test_mz_warning_confirm_is_opt_in(mz):
    w = lambda c: R(dict(rsp_cd="0001", data=dict(oder_no=5, warn_cls_code=c, warn_msg="경고"))); mz.confirm = True; mz.http.fail = [w("1")]; mz.submit("SOXL", "buy", 10, 40.); assert [c[2].get("warn_cnfr_yn") for c in mz.http.calls] == [None, "Y"]
    for c in "23":
        mz.http.fail = [w(c)]; n = len(mz.http.calls)
        with pytest.raises(BrokerError): mz.submit("SOXL", "buy", 10, 40.)
        assert len(mz.http.calls) == n + 1
def test_mz_queries_retry_and_refresh_token(mz, tmp_path):
    mz.http.fail = [E_("EGW00123"), E_("EGW00200"), requests.Timeout()]; assert mz.buying_power("SOXL", 1) == 1000.5 and mz.http.tokens == 2 and oct(os.stat(mz.tok_path).st_mode)[-3:] == "600"
    b = MeritzBroker(str(tmp_path), Http()); b.now = mz.now; b.quote("SOXL"); assert b.http.tokens == 0 and b.http.calls[0][3]["authorization"] == "Bearer t2"      # 토큰 재사용
    mz.http.fail = [E_("0760")]; n = len(mz.http.calls)
    with pytest.raises(BrokerError, match="0760 오류 상세"): mz.positions()
    assert len(mz.http.calls) == n + 1
def test_mz_quote_time(mz):
    p, t = mz.quote("SOXL"); assert p == 40.12 and t == pd.Timestamp("2026-12-22 15:00:00", tz="UTC"); mz.http.hour = "155959"; assert mz.quote("SOXL")[1] == pd.Timestamp("2026-12-21 20:59:59", tz="UTC")     # 어제 체결
def test_mz_paper_never_orders(mz, tmp_path):
    b = PaperBroker(mz, str(tmp_path / "p.json")); b.submit("SOXL", "buy", 5, 41.); assert b.positions() == dict(SOXL=5) and all(c[0] == "GET" for c in mz.http.calls)
def test_mz_trial(mz, monkeypatch):
    real = pd.Timestamp.now("UTC"); mz.quote = lambda k: (9., real); assert v4_bot.trial(mz, 0) and [c[1].split("/")[-1] for c in mz.http.calls if c[0] == "POST"] == ["buy", "cancel"] and mz.http.calls[0][2]["ovrs_stck_oder_prc"] == "8.10"
    mz.quote = lambda k: (9., real - pd.Timedelta(minutes=20))
    with pytest.raises(SystemExit): v4_bot.trial(mz, 0)
def test_mz_with_bot(mz, tmp_path):
    """봇의 주문 절차가 메리츠 연결부로 끝까지 도는지: 부분 체결 -> 취소 -> 재주문"""
    c = Clk(); f = Feed(c); f.set(i0); c.t = f.op; mz.positions = lambda: {}; mz.quote = lambda k: (40., c.t); bot = Bot(mz, f, str(tmp_path / "b.json"), 5000., c); mz.http.fill = 9; bot.to(20, 0)
    assert bot.st["pos"]["SOXL"] == 20 and abs(bot.st["cash"] - (5000 - 20 * 40.1 * 1.0004)) < 1e-6 and [c[1].split("/")[-1] for c in mz.http.calls if c[0] == "POST"] == ["buy", "cancel", "buy", "cancel", "buy"]
