"""
ETA 로그 수집기 (독립 실행 스크립트)

10분마다 한국공항공사 GW API(arrival)로 김포<->제주 국내선 운항 현황을 조회해
조회시각 / 편명 / scheduledatetime / estimateddatetime / rmkKor / fgenTime을
data/eta_log.csv 에 계속 누적 저장한다. 같은 시점에 airplanes.live/OpenSky로
해당 편의 실시간 위치가 잡히면 SkyWatch ETA(추정 도착시각)도 같이 기록한다.

demo_eta.py, app.py와 독립적인 파일이며 둘 다 건드리지 않는다.
한 주기에서 오류가 나도 스크립트는 멈추지 않고 다음 주기로 넘어간다.

실행:
    venv\\Scripts\\python.exe collect_eta.py              # 10분 주기로 계속 실행
    venv\\Scripts\\python.exe collect_eta.py --interval 5 # 주기를 5분으로 변경
    venv\\Scripts\\python.exe collect_eta.py --once        # 한 번만 수집하고 종료 (테스트용)
"""

import argparse
import csv
import json
import math
import os
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime

import requests
from dotenv import load_dotenv

from flight_id import build_flight_key, candidate_callsigns, normalize_flight_id

load_dotenv()
DATA_GO_KR_KEY = os.getenv("DATA_GO_KR_KEY")

BASE_URL = "https://apis.data.go.kr/B551178/flight-status/arrival"
ROUTES = [
    ("GMP", "CJU"),  # 출발 GMP -> 도착 CJU
    ("CJU", "GMP"),  # 출발 CJU -> 도착 GMP
]

MAX_NUM_OF_ROWS = 100  # numOfRows > 100은 서버에서 HTTP_ERROR(code 04)를 반환함 (실측 확인)
MAX_PAGES = 5

CSV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CSV_PATH = os.path.join(CSV_DIR, "eta_log.csv")
CSV_FIELDS = [
    "collected_at",  # 조회시각 (이 스크립트가 수집한 시각)
    "flightid",      # 편명 (정규화된 IATA 스타일, flight_id.normalize_flight_id 적용)
    "flight_key",    # 통합 키: 날짜+편명+출발공항+도착공항 (app.py/demo_eta.py와 공유)
    "direction",     # 방향 (GMP->CJU / CJU->GMP)
    "airline",
    "scheduledatetime",
    "estimateddatetime",
    "rmkKor",
    "fgenTime",
    "skywatch_eta",  # SkyWatch(airplanes.live/OpenSky) 실시간 위치 기반 추정 도착시각, 못 찾으면 빈 값
    # ── 2026.12.8 추가: 본 연구 변수(공동운항 제거·기체 연결·혼잡도 등)에 쓸 원본 정보 ──
    "fid",              # API 고유 운항 ID
    "codeshare",        # 공동운항 여부 (Y/N)
    "masterflightid",   # 공동운항일 때 실제 운항 편명
    "depairportcode",   # 출발 공항 코드
    "arrairportcode",   # 도착 공항 코드
    "io",               # 도착/출발 구분
    "line",             # 국내/국제
    "api_raw",          # API가 준 원본 항목 전체 (JSON) — 나중에 필요한 칸을 다시 꺼낼 수 있게
    "arr_sched_60m",    # 혼잡도: 도착 공항에 이 편 예정시각 ±30분 안에 도착 예정인 국내선 편수 (전 노선)
    "arr_sched_day",    # 혼잡도: 도착 공항의 당일 국내선 도착 예정 편수 (전 노선)
    "dep_metar",        # 날씨: 수집 시점 출발 공항 METAR 원문 (aviationweather.gov)
    "arr_metar",        # 날씨: 수집 시점 도착 공항 METAR 원문
]

ICAO = {"GMP": "RKSS", "CJU": "RKPC"}
METAR_URL = "https://aviationweather.gov/api/data/metar"

AIRPORTS = {
    "GMP": {"lat": 37.5583, "lon": 126.7906},
    "CJU": {"lat": 33.5113, "lon": 126.4928},
}


def log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ── GW API 호출 (demo_eta.py와 동일한 방어적 파싱 로직을 독립적으로 재구현) ──
def _fetch_arrivals_page(searchday: str, arr_airport: str, dep_airport: str, page_no: int):
    params = {
        "serviceKey": DATA_GO_KR_KEY,
        "pageNo": page_no,
        "numOfRows": MAX_NUM_OF_ROWS,
        "searchday": searchday,
        "airport_code": arr_airport,
        "line": "D",
        "type": "json",
    }
    if dep_airport:
        params["dep_airport_code"] = dep_airport
    resp = requests.get(BASE_URL, params=params, timeout=10)
    text = resp.text.strip()

    if text.startswith("<"):
        root = ET.fromstring(text)
        reason = root.findtext(".//returnReasonCode") or ""
        msg = root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg") or text[:200]
        raise RuntimeError(f"API 오류(XML, code={reason}): {msg}")

    data = resp.json()
    if "OpenAPI_ServiceResponse" in data:
        header = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        reason = header.get("returnReasonCode", "")
        msg = header.get("returnAuthMsg") or header.get("errMsg") or str(header)
        raise RuntimeError(f"API 오류(code={reason}): {msg}")

    body = data.get("response", {}).get("body", data.get("body", {}))
    total_count = body.get("totalCount")
    items = body.get("items", {})
    if isinstance(items, dict):
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        items = []
    return items, total_count


def fetch_arrivals(searchday: str, arr_airport: str, dep_airport: str) -> list[dict]:
    items, total_count = _fetch_arrivals_page(searchday, arr_airport, dep_airport, page_no=1)
    all_items = list(items)
    if total_count:
        page_no = 2
        while len(all_items) < total_count and page_no <= MAX_PAGES:
            more_items, _ = _fetch_arrivals_page(searchday, arr_airport, dep_airport, page_no=page_no)
            if not more_items:
                break
            all_items.extend(more_items)
            page_no += 1
    return all_items


# ── SkyWatch(실시간 위치) ETA ──
def dist_km(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2):
        return 9999
    R = 6371
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    )
    return R * 2 * math.asin(math.sqrt(a))


def get_live_aircraft() -> list[dict]:
    seen = {}
    try:
        r = requests.get(
            "https://api.airplanes.live/v2/point/35.0/125.0/500",
            headers={"User-Agent": "SkyWatch-ETA-Collector/1.0"},
            timeout=10,
        )
        if r.status_code == 200:
            for ac in r.json().get("ac", []):
                lat, lon = ac.get("lat"), ac.get("lon")
                if lat is None or lon is None:
                    continue
                gs = ac.get("gs", 0)
                alt_raw = ac.get("alt_baro", 0)
                on_ground = alt_raw == "ground"
                icao = (ac.get("hex") or "").lower()
                seen[icao] = {
                    "callsign": (ac.get("flight") or "").strip().upper(),
                    "lat": float(lat),
                    "lon": float(lon),
                    "speed_kmh": float(gs) * 1.852 if gs else 0.0,
                    "on_ground": on_ground,
                }
    except Exception as e:
        log(f"  (airplanes.live 조회 실패, 무시하고 계속: {e})")

    try:
        r2 = requests.get(
            "https://opensky-network.org/api/states/all?lamin=24&lomin=115&lamax=45&lomax=145",
            headers={"User-Agent": "SkyWatch-ETA-Collector/1.0"},
            timeout=10,
        )
        if r2.status_code == 200:
            for s in r2.json().get("states") or []:
                if not s or len(s) < 11:
                    continue
                icao = (s[0] or "").lower()
                if icao in seen:
                    continue
                lon, lat = s[5], s[6]
                if lat is None or lon is None:
                    continue
                speed_ms = s[9] or 0
                seen[icao] = {
                    "callsign": (s[1] or "").strip().upper(),
                    "lat": float(lat),
                    "lon": float(lon),
                    "speed_kmh": float(speed_ms) * 3.6,
                    "on_ground": bool(s[8]),
                }
    except Exception as e:
        log(f"  (OpenSky 조회 실패, 무시하고 계속: {e})")

    return list(seen.values())


def calc_skywatch_eta(flightid: str, dep_code: str, arr_code: str, aircraft_list: list[dict]):
    dep = AIRPORTS.get(dep_code)
    arr = AIRPORTS.get(arr_code)
    if not dep or not arr:
        return None
    candidates = set(candidate_callsigns(flightid))
    match = None
    for ac in aircraft_list:
        if ac["callsign"] in candidates:
            match = ac
            break
    if match is None or match["on_ground"] or match["speed_kmh"] <= 50:
        return None
    remain = dist_km(match["lat"], match["lon"], arr["lat"], arr["lon"])
    eta_min = remain / match["speed_kmh"] * 60
    eta_dt = datetime.now().timestamp() + eta_min * 60
    return datetime.fromtimestamp(eta_dt).strftime("%Y-%m-%d %H:%M")


# ── CSV 저장 ──
def ensure_csv():
    os.makedirs(CSV_DIR, exist_ok=True)
    if os.path.exists(CSV_PATH):
        # 열 구성이 바뀐 옛 파일은 이름을 바꿔 보관하고 새 파일로 시작 (열이 섞이지 않게)
        with open(CSV_PATH, encoding="utf-8-sig") as f:
            header = f.readline().strip().split(",")
        if header != CSV_FIELDS:
            os.rename(CSV_PATH, CSV_PATH.replace(".csv", datetime.now().strftime("_old_%Y%m%d_%H%M.csv")))
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()


def append_rows(rows: list[dict]):
    if not rows:
        return
    with open(CSV_PATH, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        for row in rows:
            writer.writerow(row)


# ── 한 사이클 ──
def get_metars() -> dict:
    """김포(RKSS)·제주(RKPC) 최신 METAR 원문. 실패하면 빈 dict (수집은 계속)."""
    try:
        r = requests.get(METAR_URL, params={"ids": ",".join(ICAO.values()), "format": "json"}, timeout=10)
        out = {}
        for m in r.json():
            out[m.get("icaoId")] = m.get("rawOb", "")
        return out
    except Exception as e:
        log(f"  METAR 조회 실패, 날씨 없이 저장: {e}")
        return {}


def get_airport_schedule(today_str: str) -> dict:
    """도착 공항별 당일 국내선 도착 예정시각 목록 (전 노선). 혼잡도 계산용. 실패하면 빈 목록."""
    sched = {}
    for arr in ICAO:
        try:
            items = fetch_arrivals(today_str, arr, None)
            times = []
            for it in items:
                lower = {k.lower(): v for k, v in it.items()}
                if (lower.get("codeshare") or "").upper() == "Y":
                    continue  # 공동운항 중복 제외
                try:
                    times.append(datetime.strptime(str(lower.get("scheduledatetime", "")), "%Y%m%d%H%M"))
                except ValueError:
                    pass
            sched[arr] = times
        except Exception as e:
            log(f"  [{arr}] 전 노선 도착 조회 실패, 혼잡도 없이 저장: {e}")
    return sched


def run_cycle():
    collected_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    today_str = datetime.now().strftime("%Y%m%d")

    rows = []
    for dep, arr in ROUTES:
        direction = f"{dep}->{arr}"
        try:
            items = fetch_arrivals(today_str, arr, dep)
        except Exception as e:
            log(f"  [{direction}] API 호출 실패, 이 방향은 건너뜀: {e}")
            continue
        for it in items:
            lower = {k.lower(): v for k, v in it.items()}
            flightid = normalize_flight_id(lower.get("flightid", ""))
            rows.append(
                {
                    "collected_at": collected_at,
                    "flightid": flightid,
                    "flight_key": build_flight_key(today_str, flightid, dep, arr),
                    "direction": direction,
                    "airline": lower.get("airline", ""),
                    "scheduledatetime": lower.get("scheduledatetime", ""),
                    "estimateddatetime": lower.get("estimateddatetime", ""),
                    "rmkKor": lower.get("rmkkor", ""),
                    "fgenTime": lower.get("fgentime", ""),
                    "skywatch_eta": "",
                    "fid": lower.get("fid", ""),
                    "codeshare": lower.get("codeshare", ""),
                    "masterflightid": lower.get("masterflightid", ""),
                    "depairportcode": lower.get("depairportcode", ""),
                    "arrairportcode": lower.get("arrairportcode", ""),
                    "io": lower.get("io", ""),
                    "line": lower.get("line", ""),
                    "api_raw": json.dumps(it, ensure_ascii=False),
                }
            )

    if not rows:
        log("  수집된 운항편이 없습니다 (API 오류 또는 데이터 없음).")
        return

    sched = get_airport_schedule(today_str)
    metars = get_metars()
    for row in rows:
        dep_code, arr_code = row["direction"].split("->")
        times = sched.get(arr_code)
        if times is not None:
            row["arr_sched_day"] = len(times)
            try:
                t0 = datetime.strptime(row["scheduledatetime"], "%Y%m%d%H%M")
                row["arr_sched_60m"] = sum(1 for t in times if abs((t - t0).total_seconds()) <= 1800)
            except ValueError:
                row["arr_sched_60m"] = ""
        row["dep_metar"] = metars.get(ICAO.get(dep_code), "")
        row["arr_metar"] = metars.get(ICAO.get(arr_code), "")

    try:
        aircraft_list = get_live_aircraft()
    except Exception as e:
        log(f"  실시간 위치 조회 실패, SkyWatch ETA 없이 저장: {e}")
        aircraft_list = []

    matched = 0
    for row in rows:
        dep_code, arr_code = row["direction"].split("->")
        eta = None
        try:
            eta = calc_skywatch_eta(row["flightid"], dep_code, arr_code, aircraft_list)
        except Exception:
            eta = None
        if eta:
            row["skywatch_eta"] = eta
            matched += 1

    append_rows(rows)
    log(f"  저장 완료: {len(rows)}건 (SkyWatch ETA 매칭 {matched}건) -> {CSV_PATH}")


def main():
    parser = argparse.ArgumentParser(description="ETA 로그 수집기 (10분 주기)")
    parser.add_argument("--interval", type=float, default=10, help="수집 주기(분). 기본 10분")
    parser.add_argument("--once", action="store_true", help="한 번만 수집하고 종료 (테스트용)")
    args = parser.parse_args()

    if not DATA_GO_KR_KEY:
        log("오류: .env 파일에 DATA_GO_KR_KEY가 설정되어 있지 않습니다. 종료합니다.")
        sys.exit(1)

    ensure_csv()
    interval_sec = args.interval * 60

    log(f"ETA 로그 수집 시작 (주기: {args.interval}분, 저장 위치: {CSV_PATH})")
    log("중단하려면 Ctrl+C 를 누르세요.")

    if args.once:
        log("[1회 테스트 수집]")
        try:
            run_cycle()
        except Exception:
            log("수집 중 오류 발생:")
            traceback.print_exc()
        return

    cycle = 0
    while True:
        cycle += 1
        cycle_start = time.monotonic()
        log(f"[사이클 {cycle}] 수집 시작")
        try:
            run_cycle()
        except KeyboardInterrupt:
            raise
        except Exception:
            log("  이번 사이클에서 오류 발생 (다음 주기로 계속 진행):")
            traceback.print_exc()

        elapsed = time.monotonic() - cycle_start
        sleep_sec = max(0.0, interval_sec - elapsed)
        try:
            time.sleep(sleep_sec)
        except KeyboardInterrupt:
            raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("사용자 중단(Ctrl+C)으로 종료합니다.")
