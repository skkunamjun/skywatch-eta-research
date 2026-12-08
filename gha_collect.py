"""GitHub Actions용 수집기: 1회 수집 후 data/eta_log/YYYY/MM/DD/ 에 파일 하나로 저장한다.

- 시간대: 워크플로 환경변수 TZ=Asia/Seoul (한국 시간 기준)
- 키: 저장소 Secret DATA_GO_KR_KEY
- 저장 후 커밋·푸시는 워크플로(.github/workflows/collect.yml)가 한다.
"""
import csv
import os
import sys
from datetime import datetime

import requests

import collect_eta as ce

# ── ADS-B 실시간 위치 스냅샷 (adsb.lol, 키 불필요, 데이터 라이선스 ODbL) ──
# 김포·제주 중간 지점 기준 반경 250NM(adsb.lol 허용 최대) 안의 항공기를 통째로 저장한다.
# 편명 매칭은 저장 후 분석 단계에서 한다 (같은 시점 비교 · 기체 연결용 등록번호 r 포함).
ADSB_URL = "https://api.adsb.lol/v2/point/35.5348/126.6417/250"
ADSB_FIELDS = ["collected_at", "hex", "flight", "r", "t", "lat", "lon",
               "alt_baro", "gs", "track", "baro_rate", "squawk", "seen_pos"]


def _folder(now):
    folder = os.path.join("data", "eta_log", now.strftime("%Y"), now.strftime("%m"), now.strftime("%d"))
    os.makedirs(folder, exist_ok=True)
    return folder


def save_adsb(now):
    """실패해도 ETA 수집에는 영향 없음."""
    try:
        r = requests.get(ADSB_URL, timeout=15)
        r.raise_for_status()
        ac = r.json().get("ac", []) or []
    except Exception as e:
        ce.log(f"  ADS-B 조회 실패, 위치 없이 진행: {e}")
        return
    path = os.path.join(_folder(now), now.strftime("adsb_%Y%m%d_%H%M.csv"))
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ADSB_FIELDS, extrasaction="ignore")
        w.writeheader()
        for a in ac:
            row = {k: a.get(k, "") for k in ADSB_FIELDS}
            row["collected_at"] = stamp
            row["flight"] = (a.get("flight") or "").strip()
            w.writerow(row)
    ce.log(f"  ADS-B 위치 저장: {len(ac)}대 -> {path}")


def save_rows(rows):
    now = datetime.now()
    folder = _folder(now)
    path = os.path.join(folder, now.strftime("eta_%Y%m%d_%H%M.csv"))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=ce.CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ce.CSV_PATH = path


def main():
    if not ce.DATA_GO_KR_KEY:
        ce.log("DATA_GO_KR_KEY가 없습니다. 저장소 Settings > Secrets에 등록하세요.")
        sys.exit(1)
    ce.append_rows = save_rows
    ce.run_cycle()
    save_adsb(datetime.now())


if __name__ == "__main__":
    main()
