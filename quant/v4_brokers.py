"""시세와 증권사 연결부. YahooFeed(키 불필요), PaperBroker(내부 모의), MeritzBroker(메리츠증권 Open API, 실계좌뿐)."""
import hashlib, json, os, time, uuid, requests, pandas as pd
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

class MeritzBroker:
    """메리츠증권 Open API (REST). 모의 서버가 없어 submit 은 언제나 실제 주문이다. 계좌는 앱키에 묶여 있다.
    키는 환경변수로만 받는다: MERITZ_APP_KEY, MERITZ_APP_SECRET. 선택: MERITZ_MAC(12자리 16진수), MERITZ_INTEGRATED_MARGIN=Y(통합증거금 계좌)"""
    name = "meritz-live"; BASE = "https://openapi.imeritz.com:9443"; EX, VND = "AX", "0066"      # SOXL, SOXS 의 시세용·주문용 거래소 코드 (메리츠 종목정보 파일)
    OK = {"0000", "0001", "5762", "5766", "5820", "5822"}; TOK = {"EGW00121", "EGW00123"}; BUSY = {"EGW00200", "EGW00201", "EGW00002"}
    def __init__(s, token_dir="data", http=None, confirm=False):
        try: s.key, s.sec = os.environ["MERITZ_APP_KEY"], os.environ["MERITZ_APP_SECRET"]
        except KeyError as e: raise SystemExit(f"환경변수 {e} 가 필요합니다")
        s.mac = (os.environ.get("MERITZ_MAC") or f"{uuid.getnode():012X}").replace(":", "").replace("-", "").upper(); s.margin = "Y" if os.environ.get("MERITZ_INTEGRATED_MARGIN") == "Y" else "N"
        s.http = http or requests.Session(); s.confirm = confirm; s.gap = .06; s.t = 0.; s.tok = None; s.tok_path = os.path.join(token_dir, ".meritz_token.json"); s.id = hashlib.sha256(s.key.encode()).hexdigest()[:12]
    def now(s): return pd.Timestamp.now("America/New_York")
    def token(s, force=False):
        good = lambda t: t and t["id"] == s.id and t["exp"] > time.time() + 600
        if not force and not good(s.tok) and os.path.exists(s.tok_path):
            try: s.tok = json.load(open(s.tok_path))
            except ValueError: s.tok = None
        if not force and good(s.tok): return s.tok["v"]
        try: j = s.http.post(s.BASE + "/oauth2/token", data=dict(grant_type="client_credentials", client_id=s.key, client_secret=s.sec, scope="login"), timeout=15).json()
        except (requests.RequestException, ValueError) as e: raise BrokerError("토큰 발급 실패: " + type(e).__name__)
        if not j.get("access_token"): raise BrokerError(f"토큰 발급 실패: {j.get('rsp_cd')} {j.get('rsp_msg')}")
        s.tok = dict(v=j["access_token"], exp=time.time() + int(j["expires_in"]), id=s.id)
        with os.fdopen(os.open(s.tok_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f: json.dump(s.tok, f)
        return s.tok["v"]
    def _send(s, method, path, data):
        h = {"authorization": "Bearer " + s.token(), "mac_address": s.mac, "User-Agent": "v4-bot"}; time.sleep(max(0, s.gap - (time.time() - s.t))); s.t = time.time()
        return s.http.request(method, s.BASE + path, headers=h, timeout=10, **({"params": data} if method == "GET" else {"json": data}))
    def _err(s, j): return BrokerError(" ".join(str(j[k]).strip() for k in ("rsp_cd", "rsp_msg", "rsp_sub_msg") if j.get(k)))
    def _get(s, path, **q):
        """조회. 오류도 HTTP 500 으로 오므로 본문의 rsp_cd 로 판정하고, 일시 오류만 재시도"""
        why = None
        for k in range(4):
            try: r = s._send("GET", path, q); j = r.json(); c = j.get("rsp_cd")
            except (requests.RequestException, ValueError) as e: why = type(e).__name__; time.sleep(.5 + k); continue
            if c in s.OK and r.status_code == 200: return j
            why = s._err(j)
            if c in s.TOK and k == 0: s.token(True); continue
            if c not in s.BUSY: raise why
            time.sleep(.5 + k)
        raise BrokerError(f"조회 재시도 초과 {path}: {why}")
    def _pages(s, path, **q):
        """연속조회. tr_cont_key 의 오른쪽 공백까지 그대로 돌려보내야 한다"""
        out = []
        for _ in range(50):
            j = s._get(path, **q); out += j.get("data") or []
            if j.get("tr_cont") != "1" and j["rsp_cd"] != "5762": return out
            if not j.get("tr_cont_key"): raise BrokerError("연속조회 키가 없습니다 " + path)
            q = dict(q, tr_cont="1", tr_cont_key=j["tr_cont_key"])
        raise BrokerError("연속조회가 끝나지 않습니다 " + path)
    def _order(s, path, body):
        """주문은 한 번만 보낸다. 응답을 못 읽으면 UnknownOrder, 거절이 분명하면 BrokerError"""
        s.token()
        try: r = s._send("POST", path, body); j = r.json(); c = j.get("rsp_cd")
        except (requests.RequestException, ValueError) as e: raise UnknownOrder(type(e).__name__)
        if not c or c == "EGW00002": raise UnknownOrder(f"HTTP {r.status_code} {c}")
        if c in s.TOK: s.token(True); raise s._err(j)
        if c not in s.OK: raise s._err(j)
        d = j.get("data") or {}; w = str(d.get("warn_cls_code", "")).strip()
        if w == "1" and s.confirm and body.get("warn_cnfr_yn") != "Y": return s._order(path, dict(body, warn_cnfr_yn="Y"))      # 경고 주문은 접수되지 않은 상태라 중복이 아니다
        if w and w != "0": raise BrokerError(f"경고로 접수되지 않음 [{w}] {d.get('warn_msg')}")
        if c != "0001" or not w or not d.get("oder_no"): raise UnknownOrder(f"예상 밖 응답 {c}")
        return str(d["oder_no"])
    def quote(s, sym):
        """마지막 체결가와 그 체결시각. 지연 시세나 어제 시세는 시각으로 드러난다"""
        d = s._get("/market/v1/overseas/trades/ticks", mrkt_div_code="OV", mrkt_cls_code=s.EX, iscd=sym, dely_rltm_cls_code="0").get("data")
        if not d: raise BrokerError(sym + " 체결 자료 없음")
        n = s.now(); h = str(d[0]["hour"]).zfill(6); t = n.normalize() + pd.Timedelta(hours=int(h[:2]), minutes=int(h[2:4]), seconds=int(h[4:]))
        if t > n + pd.Timedelta(minutes=1): t -= pd.Timedelta(days=1)       # 시각만 오므로 미래면 어제 체결
        return float(d[0]["prpr"]), t.tz_convert("UTC")
    def positions(s):
        out = {}
        for o in s._pages("/accounts/v1/me/overseas/holdings"):
            k, q = o["ovrs_stck_symb_iscd"].strip(), float(o["rmnd_dqty"])
            if k in ("SOXL", "SOXS") and o["rmnd_clcd"] != "2" and q >= 1: out[k] = out.get(k, 0) + int(q)     # 소수점 잔고(2)는 봇 대상이 아님
        return out
    def buying_power(s, sym, price):
        for o in s._get("/trading/v1/overseas/orders/estimate", intg_marg_iqry_yn=s.margin).get("data") or []:
            if o["crcd"] == "USD": return float(o["oder_crnc_oder_able_camt"])
        return 0.
    def submit(s, sym, side, qty, limit):
        return s._order("/trading/v1/overseas/orders/" + side, dict(ovrs_stck_symb_iscd=sym, ovrs_exch_vndr_idno=s.VND, oder_cls_code="01", oder_cond_cls_code="0", odqt=int(qty), ovrs_stck_oder_prc=f"{limit:.2f}"))
    def _today(s): return s._pages("/trading/v1/overseas/orders/today", cntg_cls_code="0", seln_byov_clcd="0")
    def status(s, oid, sym):
        for o in s._today():
            if str(o["oder_no"]) != str(oid) or o["ovrs_stck_symb_iscd"].strip() != sym: continue
            q, f, x = (int(float(o[k] or 0)) for k in ("odqt", "cntg_qty", "cncl_cnfr_qty")); n = int(float(o["ncnt_qty"] or 0)); dead = str(o["ovrs_stck_oder_stat_cls_code"]) in "123"
            if dead and str(o.get("ovrs_stck_rfus_reas") or "").strip(): s.why = o["ovrs_stck_rfus_reas"].strip()
            return dict(found=True, filled=f, avg=float(o["cntg_crnc_prc"] or 0) if f else 0., open=0 if dead else (n or max(0, q - f - x)))     # 미체결 0 이어도 수량이 맞지 않으면 끝난 것으로 보지 않는다
        return dict(found=False, filled=0, avg=0., open=None)
    def recent(s, sym, side, qty):
        """접수 여부가 불확실할 때 찾아볼 주문번호 목록"""
        c = "2" if side == "buy" else "1"; return [str(o["oder_no"]) for o in s._today() if o["ovrs_stck_symb_iscd"].strip() == sym and str(o["seln_byov_clcd"]) == c and int(float(o["odqt"])) == qty and str(o["oder_rctf_cncl_cls_code"]) == "0"]
    def cancel(s, oid, sym, qty):
        s._order("/trading/v1/overseas/orders/cancel", dict(oder_date=f"{s.now():%Y%m%d}", orgl_oder_no=int(oid), oder_cls_code="01", odqt=int(qty)))      # 주문일자는 미국 거래일
