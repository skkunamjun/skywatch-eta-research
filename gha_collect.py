"""GitHub Actions용 수집기: 1회 수집 후 data/eta_log/YYYY/MM/DD/ 에 파일 하나로 저장한다.

- 시간대: 워크플로 환경변수 TZ=Asia/Seoul (한국 시간 기준)
- 키: 저장소 Secret DATA_GO_KR_KEY
- 저장 후 커밋·푸시는 워크플로(.github/workflows/collect.yml)가 한다.
"""
import csv
import os
import sys
from datetime import datetime

import collect_eta as ce


def save_rows(rows):
    now = datetime.now()
    folder = os.path.join("data", "eta_log", now.strftime("%Y"), now.strftime("%m"), now.strftime("%d"))
    os.makedirs(folder, exist_ok=True)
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


if __name__ == "__main__":
    main()
