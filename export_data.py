"""발표용 분석 데이터 내보내기: D-3 ~ 오늘(D-0) 김포<->제주 도착편 원본을 data/train_raw.csv로 저장.
실행: venv\\Scripts\\python.exe export_data.py
"""
import os
from datetime import datetime
from demo_eta import build_training_frame, DATA_GO_KR_KEY

if not DATA_GO_KR_KEY:
    raise SystemExit(".env의 DATA_GO_KR_KEY가 없습니다.")
_, raw_df, errors = build_training_frame(DATA_GO_KR_KEY, [3, 2, 1, 0])
os.makedirs("data", exist_ok=True)
out = os.path.join("data", "train_raw.csv")
raw_df.to_csv(out, index=False, encoding="utf-8-sig")
print(f"저장 완료: {out} ({len(raw_df)}행, {datetime.now():%H:%M:%S})")
for e in errors:
    print("오류:", e)
