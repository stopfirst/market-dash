#!/usr/bin/env python3
"""
매크로 자금흐름 블록 — data.json 의 "macro" 키만 갱신한다.

차트보다 먼저 '돈의 방향'을 본다:
  달러 · 단기금리(2년물) · 장기금리 · 원유 · 물가(CPI) · 유동성(연준 순유동성)
  · 신용(하이일드 스프레드) · 시장 전체 · 나스닥 · 글로벌 · 섹터 공격/방어

  python macro_data.py --out data.json

브레스 계산(build_data.py)과 분리돼 있어서, 여기서 실패해도 기존 화면은 그대로다.
시세: yfinance  /  거시지표: FRED 공개 CSV(키 불필요)
"""
from __future__ import annotations
import argparse, io, json, os, sys, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (compatible; market-dash-macro/1.0)"}

# 시세(일봉 종가). 키 = 화면에 쓰는 이름
TICKERS = {
    "SPY": "SPY", "QQQ": "QQQ", "IWM": "IWM", "DIA": "DIA",
    "VIX": "^VIX", "DXY": "DX-Y.NYB", "WTI": "CL=F", "GOLD": "GC=F",
    "SHY": "SHY", "TLT": "TLT", "HYG": "HYG", "LQD": "LQD",
    "ACWI": "ACWI", "EFA": "EFA", "EEM": "EEM",
    "KOSPI": "^KS11", "USDKRW": "KRW=X", "USDJPY": "JPY=X", "BTC": "BTC-USD",
    "SMH": "SMH", "TQQQ": "TQQQ", "RSPD": "RSPD",
    "GSPC": "^GSPC", "KOSDAQ": "^KQ11", "SILVER": "SI=F",
    "SGOV": "SGOV", "BIL": "BIL", "SHV": "SHV",        # 초단기 국채(현금 파킹)
    "KRE": "KRE", "ITA": "ITA", "GRID": "GRID", "URA": "URA",  # 지역은행 · 방산 · 전력망 · 원전
    "XLK": "XLK", "XLC": "XLC", "XLY": "XLY", "XLP": "XLP", "XLE": "XLE",
    "XLF": "XLF", "XLV": "XLV", "XLI": "XLI", "XLB": "XLB", "XLRE": "XLRE", "XLU": "XLU",
}
OFFENSE = ["XLK", "XLY", "XLC", "XLF", "XLI"]      # 경기민감·성장
DEFENSE = ["XLP", "XLU", "XLV", "XLRE"]            # 방어

# FRED 시리즈
FRED = {
    "US2Y": "DGS2",            # 2년물 금리(%) — 연준 기대
    "US10Y": "DGS10",          # 10년물 금리(%)
    "CURVE": "T10Y2Y",         # 10Y-2Y (%p)
    "FFR": "DFF",              # 실효 연방기금금리
    "CPI": "CPIAUCSL",         # CPI (월)
    "CORE": "CPILFESL",        # 근원 CPI (월)
    "WALCL": "WALCL",          # 연준 총자산 (백만$, 주)
    "TGA": "WTREGEN",          # 재무부 일반계정 (백만$, 주)
    "RRP": "RRPONTSYD",        # 역레포 (십억$, 일)
    "HYOAS": "BAMLH0A0HYM2",   # 하이일드 스프레드 (%)
    "BROAD": "DTWEXBGS",       # 무역가중 달러(광의, 26개국) — BBDXY 무료 대용
    "EMUSD": "DTWEXEMEGS",     # 신흥국 대비 무역가중 달러
    "MMF": "WRMFNS",           # 개인 MMF 잔고 (십억$, 주) — 기관 MMF 는 FRED 미제공
}
# 일정: (미 동부 날짜, 이름, 미 동부 시각 "HH:MM" 또는 None). KST 표시는 자동 변환(서머타임 반영).
# 출처: FOMC = federalreserve.gov/monetarypolicy/fomccalendars.htm (2026-12-30 갱신),
#       고용·CPI = bls.gov/schedule/2027 (2026-11-09 갱신). 지난 일정은 자동으로 빠진다.
# ⚠ 2027-06 이후는 비어 있음 — 다 소진되기 전에 이어서 채울 것(남은 일정이 2개 미만이면 경고 출력).
EVENTS = [
    ("2027-01-08", "미국 12월 고용", "08:30"),
    ("2027-01-13", "미국 12월 CPI", "08:30"),
    ("2027-01-27", "FOMC 금리 결정 (1/26~27)", "14:00"),
    ("2027-02-05", "미국 1월 고용", "08:30"),
    ("2027-02-11", "미국 1월 CPI", "08:30"),
    ("2027-03-05", "미국 2월 고용", "08:30"),
    ("2027-03-10", "미국 2월 CPI", "08:30"),
    ("2027-03-17", "FOMC 금리 결정 (3/16~17, 점도표)", "14:00"),
    ("2027-04-02", "미국 3월 고용", "08:30"),
    ("2027-04-13", "미국 3월 CPI", "08:30"),
    ("2027-04-28", "FOMC 금리 결정 (4/27~28)", "14:00"),
    ("2027-05-07", "미국 4월 고용", "08:30"),
    ("2027-05-12", "미국 4월 CPI", "08:30"),
    ("2027-06-04", "미국 5월 고용", "08:30"),
    ("2027-06-09", "FOMC 금리 결정 (6/8~9, 점도표)", "14:00"),
    ("2027-06-10", "미국 5월 CPI", "08:30"),
]
_WD = "월화수목금토일"


def _kst_label(d: str, t: str | None) -> str:
    from zoneinfo import ZoneInfo
    if not t:
        dt = datetime.fromisoformat(d)
        return f"{dt.month}/{dt.day}({_WD[dt.weekday()]})"
    et = datetime.fromisoformat(f"{d}T{t}").replace(tzinfo=ZoneInfo("America/New_York"))
    k = et.astimezone(ZoneInfo("Asia/Seoul"))
    return f"{k.month}/{k.day}({_WD[k.weekday()]}) {k:%H:%M}"


PERIODS = {"d1": 1, "w1": 5, "m1": 21, "m3": 63}
KEEP = 260


def fred(series_id: str, start="2022-01-01") -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    for a in range(3):
        try:
            r = requests.get(url, timeout=30)   # FRED 는 임의 UA 를 막는다(응답 지연) — 기본 UA 사용
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            df.columns = ["d", "v"]
            df["d"] = pd.to_datetime(df["d"])
            df["v"] = pd.to_numeric(df["v"], errors="coerce")
            return df.dropna().set_index("d")["v"]
        except Exception as e:
            if a == 2:
                print(f"  ! FRED {series_id}: {e}", file=sys.stderr)
            time.sleep(2 + a * 2)
    return pd.Series(dtype=float)


def prices() -> pd.DataFrame:
    import yfinance as yf
    start = (pd.Timestamp.now("UTC") - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    syms = list(TICKERS.values())
    for a in range(3):
        try:
            df = yf.download(syms, start=start, interval="1d", auto_adjust=False,
                             progress=False, threads=True, group_by="column")
            C = df["Close"]
            V = df["Volume"]
            break
        except Exception as e:
            if a == 2:
                raise
            time.sleep(3)
    inv = {v: k for k, v in TICKERS.items()}
    C = C.rename(columns=inv).sort_index()
    V = V.rename(columns=inv).sort_index()
    C.index = pd.to_datetime(C.index).tz_localize(None)
    V.index = pd.to_datetime(V.index).tz_localize(None)
    # 미국 주식장 마지막 완결일(SPY) 기준으로 맞춘다 — 24시간 종목의 장중 봉 제거
    last = C["SPY"].dropna().index[-1]
    C = C.loc[C.index <= last]
    C = C[C["SPY"].notna()]          # 미국 거래일 축으로 통일
    V = V.reindex(C.index)
    return C.ffill(limit=3), V


def chg(s: pd.Series, n: int):
    s = s.dropna()
    if len(s) <= n or not s.iloc[-1 - n]:
        return None
    return round(float(s.iloc[-1] / s.iloc[-1 - n] - 1) * 100, 2)


def stat(s: pd.Series) -> dict:
    s = s.dropna()
    row = {"px": round(float(s.iloc[-1]), 4)}
    for k, n in PERIODS.items():
        row[k] = chg(s, n)
    row["a50"] = bool(s.iloc[-1] > s.tail(50).mean()) if len(s) >= 50 else None
    row["a200"] = bool(s.iloc[-1] > s.tail(200).mean()) if len(s) >= 200 else None
    return row


def hi52(s: pd.Series) -> dict:
    """52주(약 1년) 고점 대비 위치. near = 고점 1% 이내, new5 = 최근 5개 관측 안에 고점 갱신."""
    s = s.dropna()
    s = s[s.index > s.index[-1] - pd.Timedelta(days=365)]
    if len(s) < 20:
        return {}
    hi = float(s.max()); lo = float(s.min()); last = float(s.iloc[-1])
    return {"hi": round(hi, 3), "lo": round(lo, 3), "off": round((last / hi - 1) * 100, 2),
            "near": bool(last >= hi * 0.99), "new5": bool(s.tail(5).max() >= hi),
            "hi_d": s.idxmax().strftime("%Y-%m-%d")}


def rate_stat(s: pd.Series) -> dict:
    """금리·스프레드: 변화를 bp 로."""
    s = s.dropna()
    out = {"px": round(float(s.iloc[-1]), 3), "d": s.index[-1].strftime("%Y-%m-%d")}
    for k, days in (("w1", 7), ("m1", 30), ("m3", 91)):
        past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        out[k] = round(float(s.iloc[-1] - past.iloc[-1]) * 100) if len(past) else None
    return out


def ser(s: pd.Series, idx=None, nd=4):
    if idx is not None:
        s = s.reindex(idx)
    return [None if pd.isna(x) else round(float(x), nd) for x in s]


def sig(key, name, score, value, why):
    return {"k": key, "n": name, "s": int(score), "v": value, "why": why}


def build() -> dict:
    print("1) 시세")
    C, V = prices()
    print(f"  {C.shape[1]}종목 · 마지막 {C.index[-1].date()}")
    print("2) FRED")
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(5) as ex:
        F = dict(zip(FRED, ex.map(fred, FRED.values())))
    for k, s in F.items():
        print(f"  {k}: {s.index[-1].date() if len(s) else '실패'}")

    q = {k: stat(C[k]) for k in C.columns if C[k].dropna().size > 30}
    # 상대강도(SPY 대비, 1M) — 섹터·지수
    for k, r in q.items():
        b = q["SPY"]
        for p in ("w1", "m1", "m3"):
            if r.get(p) is not None and b.get(p) is not None:
                r["rs_" + p] = round(((1 + r[p] / 100) / (1 + b[p] / 100) - 1) * 100, 2)

    rates = {k: rate_stat(F[k]) for k in ("US2Y", "US10Y", "CURVE", "FFR", "HYOAS") if len(F[k])}
    for k in ("DXY", "USDKRW", "USDJPY", "TQQQ", "SMH"):
        if k in q:
            q[k]["h52"] = hi52(C[k])
    fx = {}
    for k in ("BROAD", "EMUSD"):
        if len(F[k]):
            r = rate_stat(F[k]); r.pop("w1", None)
            s_ = F[k].dropna()
            for kk, days in (("w1", 7), ("m1", 30), ("m3", 91)):
                past = s_[s_.index <= s_.index[-1] - pd.Timedelta(days=days)]
                r[kk] = round(float(s_.iloc[-1] / past.iloc[-1] - 1) * 100, 2) if len(past) else None
            r["h52"] = hi52(s_)
            fx[k] = r

    # 물가: YoY, 3개월 연율
    infl = {}
    for k in ("CPI", "CORE"):
        s = F[k]
        if len(s) > 15:
            # 월 축으로 맞춘 뒤 빠진 달(2025-10, 셧다운으로 미발표)은 로그 보간 — 위치 기반 shift 가 한 달 밀리는 오류 방지
            s = np.exp(np.log(s.resample("MS").last()).interpolate(limit_area="inside"))
            yoy = (s / s.shift(12) - 1) * 100
            a3 = ((s / s.shift(3)) ** 4 - 1) * 100
            infl[k] = {
                "m": s.index[-1].strftime("%Y-%m"),
                "yoy": round(float(yoy.iloc[-1]), 2),
                "yoy_prev": round(float(yoy.iloc[-2]), 2),
                "a3": round(float(a3.iloc[-1]), 2),
                "hist": [{"m": d.strftime("%Y-%m"), "yoy": round(float(v), 2)}
                         for d, v in yoy.dropna().tail(36).items()],
            }

    # 연준 순유동성 = 총자산 − TGA − 역레포 (십억$)
    liq = None
    if len(F["WALCL"]) and len(F["TGA"]) and len(F["RRP"]):
        w = F["WALCL"] / 1000.0                                   # 백만$ → 십억$
        t = F["TGA"].reindex(w.index, method="ffill") / 1000.0    # 백만$ → 십억$
        r = F["RRP"].reindex(w.index, method="ffill")
        nl = (w - t - r).dropna()
        liq = {
            "d": nl.index[-1].strftime("%Y-%m-%d"),
            "v": round(float(nl.iloc[-1])),
            "w4": round(float(nl.iloc[-1] - nl.iloc[-5])) if len(nl) > 5 else None,
            "w13": round(float(nl.iloc[-1] - nl.iloc[-14])) if len(nl) > 14 else None,
            "hist": [{"d": d.strftime("%Y-%m-%d"), "v": round(float(v))} for d, v in nl.tail(78).items()],
        }

    # ── 신호 ──────────────────────────────────────────
    S = []
    g = lambda k, p: (q.get(k) or {}).get(p)

    v = g("DXY", "m1")
    if v is not None:
        sc = 1 if v < -1 else -1 if v > 1 else 0
        S.append(sig("DXY", "달러", sc, f"1M {v:+.1f}%",
                     "달러 약세 → 위험자산·신흥국으로 돈이 나가기 쉬움" if sc > 0 else
                     "달러 강세 → 달러로 돈이 빨려 들어감, 위험자산 역풍" if sc < 0 else
                     "달러 횡보 — 방향 중립"))
    b = fx.get("BROAD"); em = fx.get("EMUSD"); dh = (q.get("DXY") or {}).get("h52") or {}
    if b and b.get("h52"):
        hot = sum(bool(x) for x in (dh.get("near"), b["h52"].get("near"), (em or {}).get("h52", {}).get("near")))
        sc = -1 if hot >= 2 else 1 if (b.get("m1") or 0) < -1 else 0
        S.append(sig("BROAD", "무역가중 달러", sc, f"광의 {b['px']:.1f} · 52주고점 대비 {b['h52']['off']:+.1f}%",
                     f"DXY·광의·신흥국 달러 중 {hot}개가 52주 고점권 — 글로벌 강달러, 수출입·신흥국 압박" if sc < 0 else
                     "무역가중 달러 약세 — 글로벌 유동성 우호" if sc > 0 else f"고점권 {hot}/3 — 강달러 압력 제한적"))
    kr, jp = q.get("USDKRW"), q.get("USDJPY")
    if kr and jp:
        a, j = kr.get("m1") or 0, jp.get("m1") or 0
        sc = -1 if a > 1 and j > 1 else 1 if a < -1 and j < -1 else 0
        S.append(sig("ASIAFX", "아시아 통화", sc, f"원 {kr['px']:,.0f} · 엔 {jp['px']:.1f}",
                     "원·엔 동반 약세 → 외국인 수급 이탈 압력" if sc < 0 else
                     "원·엔 동반 강세 → 아시아로 자금 유입" if sc > 0 else "원·엔 엇갈림 / 진정"))
    r2 = rates.get("US2Y")
    if r2 and r2.get("m1") is not None:
        v = r2["m1"]
        sc = 1 if v < -15 else -1 if v > 15 else 0
        S.append(sig("US2Y", "단기채(2년)", sc, f"{r2['px']:.2f}% · 1M {v:+d}bp",
                     "2년물 하락 → 시장이 금리인하(완화)를 반영" if sc > 0 else
                     "2년물 상승 → 긴축 기대, 밸류에이션 압박" if sc < 0 else
                     "2년물 횡보 — 연준 기대 변화 작음"))
    v = g("WTI", "m1")
    if v is not None:
        sc = -1 if v > 10 else 0
        S.append(sig("WTI", "원유", sc, f"1M {v:+.1f}%",
                     "유가 급등 → 물가 재점화·금리 부담" if sc < 0 else
                     ("유가 급락 → 물가엔 좋지만 수요 둔화 신호일 수 있음" if v < -10 else "유가 안정 — 물가 압력 제한적")))
    c = infl.get("CORE")
    if c:
        sc = 1 if c["a3"] < c["yoy"] - 0.3 else -1 if c["a3"] > c["yoy"] + 0.3 else 0
        S.append(sig("CPI", "물가(근원 CPI)", sc, f"YoY {c['yoy']:.1f}% · 3M연율 {c['a3']:.1f}%",
                     "최근 3개월 물가가 연간보다 낮음 → 둔화 추세, 완화 여지" if sc > 0 else
                     "최근 3개월 물가가 연간보다 높음 → 재가속, 긴축 리스크" if sc < 0 else
                     "물가 추세 평탄"))
    if liq and liq.get("w4") is not None:
        v = liq["w4"]
        sc = 1 if v > 100 else -1 if v < -100 else 0
        S.append(sig("LIQ", "연준 순유동성", sc, f"${liq['v']:,}B · 4주 {v:+,}B",
                     "시중 유동성 증가 → 자산가격 지지" if sc > 0 else
                     "시중 유동성 감소 → 자산가격 역풍" if sc < 0 else "유동성 큰 변화 없음"))
    h = rates.get("HYOAS")
    if h and h.get("m1") is not None:
        v = h["m1"]
        sc = 1 if v < -20 else -1 if v > 30 else 0
        S.append(sig("HY", "신용(하이일드)", sc, f"{h['px']:.2f}% · 1M {v:+d}bp",
                     "스프레드 축소 → 위험 선호, 돈이 위험자산으로" if sc > 0 else
                     "스프레드 확대 → 신용 경계, 돈이 빠져나가는 중" if sc < 0 else "신용시장 안정"))
    sp = q.get("SPY")
    if sp:
        sc = 1 if sp["a50"] and (sp["m1"] or 0) > 0 else -1 if (not sp["a50"]) and (sp["m1"] or 0) < 0 else 0
        S.append(sig("SPY", "시장 전체(S&P)", sc, f"1M {sp['m1']:+.1f}% · {'50일선 위' if sp['a50'] else '50일선 아래'}",
                     "지수 상승 추세 유지" if sc > 0 else "지수 하락 추세" if sc < 0 else "지수 방향성 약함"))
    v = g("QQQ", "rs_m1")
    if v is not None:
        sc = 1 if v > 1 else -1 if v < -1 else 0
        S.append(sig("QQQ", "나스닥 상대강도", sc, f"vs SPY 1M {v:+.1f}%",
                     "성장·기술주로 돈이 쏠림" if sc > 0 else "성장주에서 돈이 빠짐" if sc < 0 else "성장·가치 균형"))
    a, e = g("ACWI", "m1"), g("EEM", "m1")
    if a is not None and e is not None:
        sc = 1 if a > 0 and e > 0 else -1 if a < -2 and e < -2 else 0
        S.append(sig("GLOBAL", "글로벌", sc, f"ACWI {a:+.1f}% · EM {e:+.1f}%",
                     "글로벌 동반 상승 — 위험선호 확산" if sc > 0 else "글로벌 동반 약세 — 위험회피" if sc < 0 else "지역별 엇갈림"))
    off = [g(x, "m1") for x in OFFENSE if g(x, "m1") is not None]
    dfn = [g(x, "m1") for x in DEFENSE if g(x, "m1") is not None]
    if off and dfn:
        v = float(np.mean(off) - np.mean(dfn))
        sc = 1 if v > 2 else -1 if v < -2 else 0
        S.append(sig("ROT", "섹터 공격/방어", sc, f"공격−방어 1M {v:+.1f}%p",
                     "경기민감·성장 섹터로 자금 이동 (위험선호)" if sc > 0 else
                     "필수소비·유틸·헬스케어로 자금 이동 (방어)" if sc < 0 else "공격/방어 균형"))
    vx = q.get("VIX")
    if vx:
        v = vx["px"]
        sc = 1 if v < 16 else -1 if v > 25 else 0
        S.append(sig("VIX", "변동성(VIX)", sc, f"{v:.1f}",
                     "공포 낮음" if sc > 0 else "공포 높음 — 현금화·헤지 수요" if sc < 0 else "보통"))

    total = sum(x["s"] for x in S)
    secm1 = [g(x, "m1") for x in OFFENSE + DEFENSE + ["XLE", "XLB"] if g(x, "m1") is not None]
    disp = float(np.std(secm1)) if secm1 else 0.0
    spm1 = (sp or {}).get("m1") or 0
    if total >= 4 and spm1 > 0:
        regime, rdesc = "상승 유입", "달러·금리·신용·섹터가 같은 방향 — 돈이 위험자산으로 들어오는 중"
    elif total <= -4:
        regime, rdesc = "이탈", "위험자산에서 돈이 빠져 달러·채권·방어로 이동"
    elif disp >= 3.5 and abs(spm1) < 3:
        regime, rdesc = "순환", "지수는 제자리, 섹터 사이에서 돈이 옮겨 다니는 중"
    else:
        regime, rdesc = "혼조", "신호가 엇갈림 — 한쪽에 크게 베팅하기 어려운 구간"

    secs = OFFENSE + DEFENSE + ["XLE", "XLB"]
    rank = sorted([{"s": s, "w1": g(s, "rs_w1"), "m1": g(s, "rs_m1"), "m3": g(s, "rs_m3")}
                   for s in secs if g(s, "rs_m1") is not None], key=lambda x: -x["m1"])

    # ── 판단 근거 체크리스트 ──────────────────────────
    checks = []
    def chk(name, val, verdict, alert):
        checks.append({"n": name, "v": val, "t": verdict, "a": alert})
    if dh:
        chk("달러인덱스(DXY) 고점권", f"{q['DXY']['px']:.2f} · 고점 {dh['hi']:.2f} ({dh['hi_d']})",
            ("52주 고점 갱신" if dh["off"] >= -0.05 else (f"최근 5거래일 내 고점 · 현재 {dh['off']:+.1f}%" if dh["new5"] else f"고점 대비 {dh['off']:+.1f}%")), dh["near"])
    for k, nm in (("BROAD", "무역가중 달러 DTWEXBGS (BBDXY 대용)"), ("EMUSD", "신흥국 대비 달러 DTWEXEMEGS")):
        r = fx.get(k)
        if r and r.get("h52"):
            chk(nm, f"{r['px']:.2f} · 1M {r['m1']:+.1f}% ({r['d']})",
                "52주 고점권" if r["h52"]["near"] else f"고점 대비 {r['h52']['off']:+.1f}%", r["h52"]["near"])
    if kr:
        ser_ = C["USDKRW"].dropna().tail(5)
        hold = bool((ser_ >= 1340).all())
        chk("원/달러 1,340 안착", f"{kr['px']:,.1f}원 · 1W {kr['w1']:+.1f}%",
            "5거래일 연속 1,340 이상 — 안착" if hold else ("1,340 위 — 안착 확인 중" if kr["px"] >= 1340 else "1,340 아래"), hold)
    if jp:
        w1 = jp.get("w1") or 0
        calm = w1 <= -1
        chk("엔화 진정 여부", f"{jp['px']:.2f}엔 · 1W {w1:+.1f}% · 1M {jp['m1']:+.1f}%",
            "엔 강세 전환 — 진정" if calm else ("엔 약세 지속 — 아시아 통화 압박" if w1 >= 1 else "1주 횡보 — 진정 미확인"), not calm)
    top = rank[:3]; bot = rank[-2:]
    chk("자금 유입 섹터 (1M · SPY 대비 상위)", " · ".join(f"{x['s']} {x['m1']:+.1f}%" for x in top),
        "방어·내수 쪽으로 이동" if all(x["s"] in DEFENSE + ["XLI", "XLF", "XLY"] for x in top) else "공격 섹터 포함", False)
    chk("자금 이탈 섹터 (1M · SPY 대비 하위)", " · ".join(f"{x['s']} {x['m1']:+.1f}%" for x in bot), "", False)
    rd, xy = q.get("RSPD"), q.get("XLY")
    if rd and xy and rd.get("m1") is not None and xy.get("m1") is not None:
        gap = rd["m1"] - xy["m1"]
        chk("미국 내수 소비 (균등가중 RSPD vs XLY)",
            f"RSPD 1M {rd['m1']:+.1f}% · XLY {xy['m1']:+.1f}% · vs SPY {rd.get('rs_m1', 0):+.1f}%",
            ("내수 소비로 자금 유입 — 대형 성장주보다 강함" if gap > 1 and (rd.get("rs_m1") or 0) > 0
             else "내수 소비 약세 — 소비 둔화 신호" if (rd.get("rs_m1") or 0) < -1
             else "XLY와 비슷 — 내수 특이 흐름 없음"), False)
    sm = q.get("SMH")
    if sm:
        alert = (sm.get("rs_m1") or 0) < -3
        chk("반도체 SMH", f"${sm['px']:.1f} · 1M {sm['m1']:+.1f}% · vs SPY {sm.get('rs_m1', 0):+.1f}%",
            ("50일선 위" if sm["a50"] else "50일선 아래") + (" · 상대약세" if alert else ""), alert)


    # ── 보충 체크: 현금 대피 · 추세 · 순환 테마 ─────────────
    extra = []
    def ext(name, val, verdict, alert):
        extra.append({"n": name, "v": val, "t": verdict, "a": alert})
    # 1) 초단기 국채 ETF 거래대금 — 현금 파킹 수요 대용
    try:
        dv = sum((C[k] * V[k]).fillna(0) for k in ("SGOV", "BIL", "SHV") if k in C and k in V)
        r20 = float(dv.tail(20).mean() / dv.tail(60).mean())
        ext("초단기 국채 ETF 거래대금 (SGOV·BIL·SHV)", f"20일 평균 ${dv.tail(20).mean()/1e9:.2f}B/일 · 60일 대비 {r20:.2f}배",
            "현금 파킹 수요 급증 — 돈이 단기채로 대피" if r20 >= 1.25 else
            "평소보다 많음 — 대피 수요 증가" if r20 >= 1.1 else "평소 수준", r20 >= 1.1)
    except Exception as e:
        print(f"  ! T-bill 거래대금: {e}", file=sys.stderr)
    mm = F.get("MMF")
    if mm is not None and len(mm) > 5:
        w4 = float(mm.iloc[-1] - mm.iloc[-5])
        ext("개인 MMF 잔고 (WRMFNS)", f"${mm.iloc[-1]:,.0f}B · 4주 {w4:+,.0f}B ({mm.index[-1]:%Y-%m-%d})",
            "MMF로 현금 유입" if w4 > 20 else "MMF에서 현금 유출" if w4 < -20 else "변화 작음", w4 > 20)
    # 2) 추세: 200일선 · 고점 대비 낙폭
    for k, nm in (("SPY", "S&P(SPY)"), ("QQQ", "나스닥(QQQ)"), ("SMH", "반도체(SMH)")):
        s_ = C[k].dropna() if k in C else None
        if s_ is None or len(s_) < 200:
            continue
        ma = float(s_.tail(200).mean()); dd = float(s_.iloc[-1] / s_.tail(252).max() - 1) * 100
        gap = float(s_.iloc[-1] / ma - 1) * 100
        ext(f"{nm} 200일선·낙폭", f"200일선 대비 {gap:+.1f}% · 52주 고점 대비 {dd:+.1f}%",
            ("200일선 아래 — 하락 추세(CTA 매도 구간)" if gap < 0 else "200일선 위 — 큰 추세 유지"), gap < 0)
    # 3) 거래량 + 횡보: '돈 없는 시장에서 횡보 = 하락'
    sv = V["SPY"].dropna() if "SPY" in V else None
    if sv is not None and len(sv) > 60:
        vr = float(sv.tail(20).mean() / sv.tail(60).mean())
        spm = (q.get("SPY") or {}).get("w1") or 0
        flat = abs(spm) < 1.5
        money_out = sum(1 for x in S if x["k"] in ("LIQ", "HY", "VIX") and x["s"] < 0) >= 2
        ext("S&P 거래량·횡보 판정", f"거래량 20일/60일 {vr:.2f}배 · 1W {spm:+.1f}%",
            ("횡보 + 돈 빠지는 장 → 하락 쪽" if flat and money_out else
             "횡보 + 돈 들어오는 장 → 상승 쪽" if flat else
             "횡보 아님 — 방향 진행 중"), flat and money_out)
    # 4) 금리 곡선 이동 방식
    r2, r10 = rates.get("US2Y"), rates.get("US10Y")
    if r2 and r10 and r2.get("m1") is not None and r10.get("m1") is not None:
        d2, d10 = r2["m1"], r10["m1"]
        if d10 <= -10 and abs(d2) < 10:
            t = "장기만 하락, 단기 고정 — 경기 둔화 걱정"
        elif d2 < d10 - 10:
            t = "단기 하락 주도 — 금리 인하 기대"
        elif d10 > d2 + 10:
            t = "장기 상승 주도 — 재정·기간 프리미엄 부담"
        elif d2 > 10 and d10 > 10:
            t = "단·장기 동반 상승 — 긴축 압력"
        else:
            t = "평행 이동 — 특이 신호 없음"
        ext("금리 곡선 (1M 변화)", f"2년 {d2:+d}bp · 10년 {d10:+d}bp", t, d10 <= -10 and abs(d2) < 10 or (d2 > 10 and d10 > 10))
    # 5) 순환 테마 (SPY 대비 1M)
    def rs(k):
        return (q.get(k) or {}).get("rs_m1")
    th = [(k, rs(k)) for k in ("GRID", "URA", "ITA", "XLI") if rs(k) is not None]
    if th:
        smr = rs("SMH")
        avg = float(np.mean([v for _, v in th]))
        ext("AI 반도체 → 전력망·원전·방산·산업재", " · ".join(f"{k} {v:+.1f}%" for k, v in th) + (f" · SMH {smr:+.1f}%" if smr is not None else ""),
            ("실물 설비 쪽으로 순환 중" if smr is not None and avg > smr + 3 and avg > 0 else
             "실물 설비도 약세 — 순환보다 이탈" if avg < -2 else "뚜렷한 순환 없음"), False)
    v = rs("IWM")
    if v is not None:
        ext("소형주 순환 (IWM vs SPY)", f"1M {v:+.1f}% · 1W {(q.get('IWM') or {}).get('rs_w1') or 0:+.1f}%",
            "소형주로 순환 유입" if v > 1 else "소형주 약세" if v < -1 else "중립", False)
    v = rs("KRE")
    if v is not None:
        ext("지역은행 (KRE vs SPY) — 신용 위험", f"1M {v:+.1f}% · 1M 절대 {(q.get('KRE') or {}).get('m1') or 0:+.1f}%",
            "지역은행 상대약세 — 신용 경계" if v < -3 else "지역은행 안정", v < -3)
    g1, s1 = (q.get("GOLD") or {}).get("w1"), (q.get("SPY") or {}).get("w1")
    if g1 is not None and s1 is not None:
        ext("금·은 (안전자산 / 현금화 투매)", f"금 1W {g1:+.1f}% · 은 1W {(q.get('SILVER') or {}).get('w1') or 0:+.1f}% · SPY 1W {s1:+.1f}%",
            ("주식과 금 동반 하락 — 현금 마련용 투매" if g1 < -1 and s1 < -1 else
             "금이 먼저 반등 — 반등 선행 신호" if g1 > 1 and g1 > s1 else "특이 신호 없음"), g1 < -1 and s1 < -1)
    kq, ks = q.get("KOSDAQ"), q.get("KOSPI")
    if kq and ks and kq.get("m1") is not None:
        ext("코스닥 vs 코스피", f"코스닥 1W {kq['w1']:+.1f}% · 1M {kq['m1']:+.1f}% / 코스피 1W {ks['w1']:+.1f}% · 1M {ks['m1']:+.1f}%",
            "코스닥 상대강세" if kq["m1"] > ks["m1"] + 1 else "코스피 상대강세" if kq["m1"] < ks["m1"] - 1 else "비슷", False)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    events = [{"d": d, "n": n, "kst": _kst_label(d, t)} for d, n, t in EVENTS if d >= today]
    if len(events) < 2:
        print(f"  ! 일정(EVENTS) 남은 항목 {len(events)}개 — macro_data.py EVENTS 보충 필요", file=sys.stderr)

    idx = C.index[-KEEP:]
    series = {k: ser(C[k], idx) for k in C.columns}
    for k in ("US2Y", "US10Y", "HYOAS"):
        if len(F[k]):
            series[k] = ser(F[k].reindex(F[k].index.union(idx)).ffill(), idx, 3)

    return {
        "asof": C.index[-1].strftime("%Y-%m-%d"),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00"),
        "regime": regime, "regime_desc": rdesc, "score": total, "max": len(S),
        "dispersion": round(disp, 2),
        "signals": S,
        "checks": checks, "fx": fx, "extra": extra, "events": events,
        "q": q, "rates": rates, "infl": infl, "liq": liq,
        "sector_rank": rank,
        "dates": [d.strftime("%Y-%m-%d") for d in idx],
        "series": series,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data.json")
    a = ap.parse_args()
    try:
        m = build()
    except Exception as e:
        print(f"! 매크로 블록 실패 — 기존 값 유지: {e}", file=sys.stderr)
        return
    d = {}
    if os.path.exists(a.out):
        d = json.load(open(a.out, encoding="utf-8"))
    d["macro"] = m
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
    print(f"완료 → {a.out}  국면 {m['regime']} ({m['score']:+d}/{m['max']})")


if __name__ == "__main__":
    main()
