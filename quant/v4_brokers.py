"""시세와 증권사 연결부. YahooFeed(키 불필요), PaperBroker(내부 모의), KisBroker(한국투자증권 모의/실전)."""
import json, os, time, requests, pandas as pd
class UnknownOrder(Exception): "주문이 접수됐는지 알 수 없음"
class BrokerError(Exception): "증권사가 거절함"

class YahooFeed:
    def _get(s, sym):
        r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1m&range=1d&includePrePost=false", headers={"User-Agent": "Mozilla/5.0"}, timeout=8); r.raise_for_status(); return r.json()["chart"]["result"][0]
    def quote(s, sym):
        """(현재가, 체결시각 UTC)"""
        m = s._get(sym)["meta"]; return float(m["regularMarketPrice"]), pd.Timestamp(m["regularMarketTime"], unit="s", tz="UTC")
    def bars(s, sym):
        """오늘 정규장 1분봉 (시작시각 UTC)"""
        j = s._get(sym); q = j["indicators"]["quote"][0]; return pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime(j.get("timestamp", []), unit="s", utc=True)).dropna()

class PaperBroker:
    """현재가 ± 밀림으로 즉시 체결되는 내부 모의계좌. 파일에 잔고 저장"""
    name = "paper"
    def __init__(s, feed, path, slip=.0005):
        s.feed, s.path, s.slip = feed, path, slip; s.d = json.load(open(path)) if os.path.exists(path) else dict(pos={}, orders={}, n=0)
    def positions(s): return {k: v for k, v in s.d["pos"].items() if v}
    def buying_power(s, sym, price): return float("inf")
    def quote(s, sym): return s.feed.quote(sym)
    def submit(s, sym, side, qty, limit):
        p = s.feed.quote(sym)[0] * (1 + s.slip if side == "buy" else 1 - s.slip); ok = p <= limit if side == "buy" else p >= limit
        if side == "sell" and s.d["pos"].get(sym, 0) < qty: raise BrokerError("보유 수량 부족")
        s.d["n"] += 1; o = str(s.d["n"]); s.d["orders"][o] = dict(filled=qty if ok else 0, avg=p if ok else 0., open=0 if ok else qty)
        if ok: s.d["pos"][sym] = s.d["pos"].get(sym, 0) + (qty if side == "buy" else -qty)
        s.d["orders"] = dict(list(s.d["orders"].items())[-50:]); json.dump(s.d, open(s.path, "w")); return o
    def status(s, oid, sym): return dict(s.d["orders"][oid], found=True)
    def cancel(s, oid, sym, qty): s.d["orders"][oid]["open"] = 0
    def recent(s, sym, side, qty): return []

class KisBroker:
    """한국투자증권 해외주식 REST. 키는 환경변수로만 받는다: KIS_APP_KEY, KIS_APP_SECRET, KIS_ACCOUNT(8자리-2자리)"""
    EX = "AMEX"; Q = "AMS"      # SOXL, SOXS 는 NYSE Arca -> KIS 에서는 아멕스 코드
    def __init__(s, live, token_dir="data", http=None):
        s.live = live; s.name = "kis-live" if live else "kis-paper"; s.http = http or requests.Session(); s.base = "https://openapi.koreainvestment.com:9443" if live else "https://openapivts.koreainvestment.com:29443"
        try: s.key, s.sec, acc = (os.environ[k] for k in ("KIS_APP_KEY", "KIS_APP_SECRET", "KIS_ACCOUNT"))
        except KeyError as e: raise SystemExit(f"환경변수 {e} 가 필요합니다")
        s.cano, _, s.prdt = acc.partition("-")
        if len(s.cano) != 8 or len(s.prdt) != 2: raise SystemExit("KIS_ACCOUNT 는 12345678-01 형식이어야 합니다")
        s.gap = .1 if live else 1.05; s.t = 0.; s.tok_path = os.path.join(token_dir, f".{s.name}_token.json"); s.tok = None
    def token(s, force=False):
        if s.tok and not force and s.tok["exp"] > time.time() + 600: return s.tok["v"]
        if not force and os.path.exists(s.tok_path):
            s.tok = json.load(open(s.tok_path))
            if s.tok["exp"] > time.time() + 600 and s.tok["key"] == s.key[-4:]: return s.tok["v"]
        r = s.http.post(s.base + "/oauth2/tokenP", json=dict(grant_type="client_credentials", appkey=s.key, appsecret=s.sec), timeout=10); r.raise_for_status(); j = r.json()
        s.tok = dict(v=j["access_token"], exp=time.time() + int(j.get("expires_in", 86400)), key=s.key[-4:]); fd = os.open(s.tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f: json.dump(s.tok, f)
        return s.tok["v"]
    def _call(s, method, path, tr, data, order=False, cont=""):
        """조회는 재시도. 신규 주문은 절대 재전송하지 않는다 (중복 주문 방지)"""
        if tr[0] == "T" and not s.live: tr = "V" + tr[1:]
        for k in range(1 if order else 4):
            time.sleep(max(0, s.gap - (time.time() - s.t))); s.t = time.time(); h = {"content-type": "application/json; charset=utf-8", "authorization": "Bearer " + s.token(), "appkey": s.key, "appsecret": s.sec, "tr_id": tr, "custtype": "P", "tr_cont": cont}
            try: r = s.http.request(method, s.base + path, headers=h, timeout=10, **({"params": data} if method == "GET" else {"data": json.dumps(data)})); j = r.json()
            except (requests.RequestException, ValueError) as e:
                if order: raise UnknownOrder(type(e).__name__)
                time.sleep(1 + k); continue
            if j.get("rt_cd") == "0": return j, r.headers
            if j.get("msg_cd") == "EGW00201" and not order: time.sleep(1 + k); continue
            if j.get("msg_cd") in ("EGW00121", "EGW00123") and not order and k == 0: s.token(True); continue
            if order and r.status_code >= 500 and not j.get("msg_cd"): raise UnknownOrder(str(r.status_code))
            raise BrokerError(f"{j.get('msg_cd')} {j.get('msg1', '').strip()}")
        raise BrokerError("조회 재시도 초과 " + path)
    def _acct(s, **k): return dict(CANO=s.cano, ACNT_PRDT_CD=s.prdt, **k)
    def quote(s, sym):
        """KIS 현재가에는 체결시각이 없다. 봇이 가격·거래량 변화로 멈춘 시세를 가려낸다"""
        o = s._call("GET", "/uapi/overseas-price/v1/quotations/price", "HHDFS00000300", dict(AUTH="", EXCD=s.Q, SYMB=sym))[0]["output"]
        if not o.get("last"): raise BrokerError("현재가 비어 있음")
        s.sig = getattr(s, "sig", {}); v = (o["last"], o.get("tvol")); old = s.sig.get(sym)
        if old is None: s.sig[sym] = (v, pd.Timestamp(0, tz="UTC"))      # 첫 조회는 어제 값일 수 있으니 한 번 바뀐 뒤부터 유효
        elif old[0] != v: s.sig[sym] = (v, pd.Timestamp.now("UTC"))
        return float(o["last"]), s.sig[sym][1]
    def positions(s):
        out = {}; fk = nk = cont = ""
        while True:
            j, h = s._call("GET", "/uapi/overseas-stock/v1/trading/inquire-balance", "TTTS3012R", s._acct(OVRS_EXCG_CD=s.EX, TR_CRCY_CD="USD", CTX_AREA_FK200=fk, CTX_AREA_NK200=nk), cont=cont)
            for o in j.get("output1", []):
                if o["ovrs_pdno"] in ("SOXL", "SOXS") and int(float(o["ovrs_cblc_qty"])): out[o["ovrs_pdno"]] = int(float(o["ovrs_cblc_qty"]))
            if h.get("tr_cont") not in ("M", "F"): return out
            fk, nk, cont = j["ctx_area_fk200"], j["ctx_area_nk200"], "N"
    def buying_power(s, sym, price):
        return float(s._call("GET", "/uapi/overseas-stock/v1/trading/inquire-psamount", "TTTS3007R", s._acct(OVRS_EXCG_CD=s.EX, OVRS_ORD_UNPR=f"{price:.2f}", ITEM_CD=sym))[0]["output"]["ovrs_ord_psbl_amt"])
    def submit(s, sym, side, qty, limit):
        tr = "TTTT1002U" if side == "buy" else ("TTTT1006U" if s.live else "TTTT1001U")   # 모의 매도만 번호가 다르다 (VTTT1001U)
        return s._call("POST", "/uapi/overseas-stock/v1/trading/order", tr, s._acct(OVRS_EXCG_CD=s.EX, PDNO=sym, ORD_QTY=str(int(qty)), OVRS_ORD_UNPR=f"{limit:.2f}", CTAC_TLNO="", MGCO_APTM_ODNO="", SLL_TYPE="" if side == "buy" else "00", ORD_SVR_DVSN_CD="0", ORD_DVSN="00"), order=True)[0]["output"]["ODNO"]
    def _orders(s):
        t = pd.Timestamp.now("America/New_York"); a = "%" if s.live else ""; out = []; fk = nk = cont = ""
        while True:
            j, h = s._call("GET", "/uapi/overseas-stock/v1/trading/inquire-ccnl", "TTTS3035R", s._acct(PDNO=a, ORD_STRT_DT=f"{t:%Y%m%d}", ORD_END_DT=f"{t:%Y%m%d}", SLL_BUY_DVSN="00", CCLD_NCCS_DVSN="00", OVRS_EXCG_CD=a, SORT_SQN="DS", ORD_DT="", ORD_GNO_BRNO="", ODNO="", CTX_AREA_NK200=nk, CTX_AREA_FK200=fk), cont=cont)
            out += j.get("output", [])
            if h.get("tr_cont") not in ("M", "F"): return out
            fk, nk, cont = j["ctx_area_fk200"], j["ctx_area_nk200"], "N"
    def status(s, oid, sym):
        for o in s._orders():
            if o["odno"].lstrip("0") == str(oid).lstrip("0"):
                if o.get("rjct_rson_name", "").strip(): return dict(found=True, filled=0, avg=0., open=0)
                return dict(found=True, filled=int(float(o["ft_ccld_qty"] or 0)), avg=float(o["ft_ccld_unpr3"] or 0), open=int(float(o["nccs_qty"] or 0)))
        return dict(found=False, filled=0, avg=0., open=None)
    def recent(s, sym, side, qty):
        """접수 여부가 불확실할 때 찾아볼 주문번호 목록"""
        c = "02" if side == "buy" else "01"; return [o["odno"] for o in s._orders() if o["pdno"] == sym and o["sll_buy_dvsn_cd"] == c and int(float(o["ft_ord_qty"])) == qty and not o.get("orgn_odno", "").strip("0 ")]
    def cancel(s, oid, sym, qty):
        s._call("POST", "/uapi/overseas-stock/v1/trading/order-rvsecncl", "TTTT1004U", s._acct(OVRS_EXCG_CD=s.EX, PDNO=sym, ORGN_ODNO=oid, RVSE_CNCL_DVSN_CD="02", ORD_QTY=str(int(qty)), OVRS_ORD_UNPR="0", MGCO_APTM_ODNO="", ORD_SVR_DVSN_CD="0"), order=True)
