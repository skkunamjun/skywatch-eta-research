"""
발표용 실시간 ETA 비교 데모 (김포<->제주 국내선)

- "공식 예상 도착시각"(한국공항공사 GW API estimateddatetime),
  "SkyWatch ETA"(airplanes.live/OpenSky 실시간 위치 기반 Haversine 추정),
  "간이 ML 예측 도착시각"(최근 3일 데이터로 학습한 LinearRegression/RandomForest/XGBoost)을
  나란히 비교하는 Streamlit 데모.
- app.py(운영 대시보드)는 건드리지 않는 완전히 독립된 파일. (SkyWatch ETA 계산 로직은
  app.py의 calc_flight_progress/dist_km과 동일한 방식을 이 파일 안에서 독립적으로 재구현한 것)

실행:
    venv\\Scripts\\python.exe -m streamlit run demo_eta.py
"""

import math
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from flight_id import build_flight_key, candidate_callsigns, normalize_flight_id

# ── 설정 ──
load_dotenv()
DATA_GO_KR_KEY = os.getenv("DATA_GO_KR_KEY")

BASE_URL = "https://apis.data.go.kr/B551178/flight-status/arrival"

ROUTES = [
    ("GMP", "CJU"),  # 출발 GMP -> 도착 CJU
    ("CJU", "GMP"),  # 출발 CJU -> 도착 GMP
]

DATETIME_FORMATS = ["%Y%m%d%H%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y%m%d%H%M%S"]

# ── SkyWatch ETA (실시간 위치 기반) 설정 ──
AIRPORTS = {
    "GMP": {"lat": 37.5583, "lon": 126.7906},
    "CJU": {"lat": 33.5113, "lon": 126.4928},
}

def dist_km(lat1, lon1, lat2, lon2):
    """두 좌표 사이 거리(km) - Haversine. app.py의 동일 함수를 독립적으로 재구현."""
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


@st.cache_data(ttl=30, show_spinner=False)
def get_live_aircraft() -> list[dict]:
    """airplanes.live + OpenSky 병합 실시간 위치 (한반도 bbox). app.py get_flights()와 동일한 접근."""
    seen = {}
    try:
        r = requests.get(
            "https://api.airplanes.live/v2/point/35.0/125.0/500",
            headers={"User-Agent": "SkyWatch-ETA-Demo/1.0"},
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
                    "speed_kmh": float(gs) * 1.852 if gs else 0.0,  # knots -> km/h
                    "on_ground": on_ground,
                }
    except Exception:
        pass

    try:
        r2 = requests.get(
            "https://opensky-network.org/api/states/all?lamin=24&lomin=115&lamax=45&lomax=145",
            headers={"User-Agent": "SkyWatch-ETA-Demo/1.0"},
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
    except Exception:
        pass

    return list(seen.values())


def calc_skywatch_eta(flightid: str, dep_code: str, arr_code: str, aircraft_list: list[dict]):
    """실시간 위치 기반 ETA. 매칭되는 항공기를 못 찾거나 지상/저속이면 None."""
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
    return datetime.now() + timedelta(minutes=eta_min)


# ── API 호출 ──
MAX_NUM_OF_ROWS = 100  # numOfRows > 100은 서버에서 HTTP_ERROR(code 04)를 반환함 (실측 확인)
MAX_PAGES = 5  # 안전장치: 하루치 데이터가 비정상적으로 많을 경우 무한 루프 방지


def _fetch_arrivals_page(searchday: str, arr_airport: str, dep_airport: str, key: str, page_no: int):
    """단일 페이지 호출. 반환: (item 리스트, totalCount or None, 진단 메시지 or None)."""
    params = {
        "serviceKey": key,
        "pageNo": page_no,
        "numOfRows": MAX_NUM_OF_ROWS,
        "searchday": searchday,
        "airport_code": arr_airport,
        "dep_airport_code": dep_airport,
        "line": "D",
        "type": "json",
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=10)
    except Exception as e:
        return [], None, f"요청 실패: {e}"

    text = resp.text.strip()

    # data.go.kr은 인증/파라미터 오류 시 JSON이 아니라 XML 에러 envelope을 줄 때가 있음
    if text.startswith("<"):
        try:
            root = ET.fromstring(text)
            reason = root.findtext(".//returnReasonCode") or ""
            msg = root.findtext(".//returnAuthMsg") or root.findtext(".//errMsg") or text[:200]
            return [], None, f"API 오류(XML, code={reason}): {msg}"
        except Exception:
            return [], None, f"알 수 없는 XML 응답: {text[:200]}"

    try:
        data = resp.json()
    except Exception as e:
        return [], None, f"JSON 파싱 실패: {e} / raw: {text[:200]}"

    # OpenAPI_ServiceResponse 형태의 에러 envelope (JSON으로 내려오는 경우)
    if "OpenAPI_ServiceResponse" in data:
        header = data["OpenAPI_ServiceResponse"].get("cmmMsgHeader", {})
        reason = header.get("returnReasonCode", "")
        msg = header.get("returnAuthMsg") or header.get("errMsg") or str(header)
        return [], None, f"API 오류(code={reason}): {msg}"

    body = data.get("response", {}).get("body", data.get("body", {}))
    total_count = body.get("totalCount")
    items = body.get("items", {})
    if isinstance(items, dict):
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        items = []

    return items, total_count, None


def fetch_arrivals(searchday: str, arr_airport: str, dep_airport: str, key: str) -> tuple[list[dict], str | None]:
    """arr_airport에 도착하는, dep_airport에서 출발한 국내선 운항편 전체 목록 (필요시 페이지네이션).

    반환: (item 리스트, 진단 메시지 or None). 실패 시 빈 리스트를 반환하고 UI로 예외를 올리지 않음.
    """
    items, total_count, err = _fetch_arrivals_page(searchday, arr_airport, dep_airport, key, page_no=1)
    if err:
        return [], err

    all_items = list(items)
    if total_count:
        page_no = 2
        while len(all_items) < total_count and page_no <= MAX_PAGES:
            more_items, _, err2 = _fetch_arrivals_page(searchday, arr_airport, dep_airport, key, page_no=page_no)
            if err2:
                break
            if not more_items:
                break
            all_items.extend(more_items)
            page_no += 1

    return all_items, None


def _parse_dt(value) -> pd.Timestamp:
    if value is None or value == "":
        return pd.NaT
    s = str(value).strip()
    for fmt in DATETIME_FORMATS:
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    parsed = pd.to_datetime(s, errors="coerce")
    return parsed


def build_training_frame(key: str, days_ago: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """D-days_ago 치 양방향 데이터를 모두 모음.

    반환: (train_df: '도착' 완료 + delay_min 계산된 학습용 subset, raw_df: 날짜별 요약용 전체 원본, errors)
    """
    rows = []
    errors = []
    today = datetime.now().date()

    for n in days_ago:
        d = today - timedelta(days=n)
        day_str = d.strftime("%Y%m%d")
        for dep, arr in ROUTES:
            items, err = fetch_arrivals(day_str, arr, dep, key)
            if err:
                errors.append(f"[D-{n} {dep}->{arr}] {err}")
                continue
            for it in items:
                it = dict(it)
                it["_date"] = day_str
                it["_direction"] = f"{dep}->{arr}"
                rows.append(it)

    if not rows:
        return pd.DataFrame(), pd.DataFrame(), errors

    raw_df = pd.DataFrame(rows)
    raw_df = raw_df.rename(columns={c: c.lower() for c in raw_df.columns})

    required = {"scheduledatetime", "estimateddatetime", "rmkkor", "flightid", "airline"}
    missing = required - set(raw_df.columns)
    if missing:
        errors.append(f"응답에 예상 필드가 없습니다 (누락: {sorted(missing)}, 실제 필드: {sorted(raw_df.columns)})")
        return pd.DataFrame(), pd.DataFrame(), errors

    raw_df["scheduled_dt"] = raw_df["scheduledatetime"].apply(_parse_dt)
    raw_df["estimated_dt"] = raw_df["estimateddatetime"].apply(_parse_dt)
    raw_df["delay_min"] = (raw_df["estimated_dt"] - raw_df["scheduled_dt"]).dt.total_seconds() / 60.0

    train_df = raw_df[raw_df["rmkkor"].astype(str).str.strip() == "도착"].copy()
    train_df = train_df.dropna(subset=["scheduled_dt", "estimated_dt", "delay_min"])

    return train_df, raw_df, errors


def build_date_summary(raw_df: pd.DataFrame) -> pd.DataFrame:
    """날짜별 편수/평균지연/중앙값/30분이상지연비율/결항수 요약."""
    if raw_df.empty:
        return pd.DataFrame()

    rows = []
    for date_str, g in raw_df.groupby("_date"):
        arrived = g[g["rmkkor"].astype(str).str.strip() == "도착"].dropna(subset=["delay_min"])
        cancelled = (g["rmkkor"].astype(str).str.strip() == "결항").sum()
        rows.append(
            {
                "날짜": f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}",
                "편수": len(g),
                "평균지연(분)": round(arrived["delay_min"].mean(), 1) if not arrived.empty else None,
                "중앙값(분)": round(arrived["delay_min"].median(), 1) if not arrived.empty else None,
                "30분이상지연비율(%)": round((arrived["delay_min"] >= 30).mean() * 100, 1) if not arrived.empty else None,
                "결항수": int(cancelled),
            }
        )
    return pd.DataFrame(rows).sort_values("날짜").reset_index(drop=True)


def _prev_delay_leakage_safe(group: pd.DataFrame) -> pd.Series:
    """같은 (날짜, 항공사) 내에서, 예측 시점(해당 편 예정시각) 70분 전까지
    이미 도착 확정(estimated_dt 확정)된 가장 최근 편의 지연만 사용 (데이터 누출 차단)."""
    group = group.sort_values("scheduled_dt")
    out = []
    for _, row in group.iterrows():
        cutoff = row["scheduled_dt"] - pd.Timedelta(minutes=70)
        prev = group[(group["scheduled_dt"] < row["scheduled_dt"]) & (group["estimated_dt"] <= cutoff)]
        out.append(prev["delay_min"].iloc[-1] if len(prev) else 0.0)
    return pd.Series(out, index=group.index)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.sort_values(["_date", "airline", "scheduled_dt"]).copy()
    df["sched_hour"] = df["scheduled_dt"].dt.hour
    df["dow"] = df["scheduled_dt"].dt.dayofweek
    df["direction"] = df["_direction"]
    df["prev_delay"] = df.groupby(["_date", "airline"], group_keys=False).apply(_prev_delay_leakage_safe)
    return df


FEATURE_NUM = ["sched_hour", "dow", "prev_delay"]
FEATURE_CAT = ["airline", "direction"]


def build_preprocessing_pipeline() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), FEATURE_CAT),
        ],
        remainder="passthrough",
    )


OUTLIER_DELAY_THRESHOLD_MIN = 180  # 지연 180분 이상 = 이상치로 간주 (결항은 애초에 delay_min이 없어 학습셋에서 자동 제외됨)


def _fit_models(train_df: pd.DataFrame):
    X_train = train_df[FEATURE_CAT + FEATURE_NUM]
    y_train = train_df["delay_min"]

    pipes = {
        "lr": Pipeline([("prep", build_preprocessing_pipeline()), ("model", LinearRegression())]),
        "rf": Pipeline(
            [("prep", build_preprocessing_pipeline()), ("model", RandomForestRegressor(n_estimators=200, random_state=42))]
        ),
        "xgb": Pipeline(
            [
                ("prep", build_preprocessing_pipeline()),
                ("model", XGBRegressor(n_estimators=200, max_depth=4, random_state=42, verbosity=0)),
            ]
        ),
    }
    for pipe in pipes.values():
        pipe.fit(X_train, y_train)
    return pipes


def _eval_models(pipes: dict, test_df: pd.DataFrame) -> dict:
    X_test = test_df[FEATURE_CAT + FEATURE_NUM]
    y_test = test_df["delay_min"]
    return {key: mean_absolute_error(y_test, pipe.predict(X_test)) for key, pipe in pipes.items()}


@st.cache_resource(ttl=900, show_spinner="최근 3일 데이터로 모델 학습 중...")
def train_models(key: str, today_str: str):
    """today_str은 캐시 키를 하루 단위로만 갱신하기 위한 용도(값 자체는 쓰지 않음).

    반환 dict 키:
      models: 전체(이상치 포함) 데이터로 학습한 실시간 예측용 파이프라인 {lr, rf, xgb}
      mae_included / mae_excluded: {lr, rf, xgb} MAE (이상치 포함/제외 학습, 동일 holdout으로 평가)
      baseline_mae: 예정시각 기준(Schedule, 스케줄 그대로)의 holdout MAE
      date_summary: 날짜별 요약 DataFrame
      train_df, errors
    """
    train_df, raw_df, errors = build_training_frame(key, days_ago=[3, 2, 1])
    train_df = add_features(train_df)
    date_summary = build_date_summary(raw_df)

    empty = {
        "models": {"lr": None, "rf": None, "xgb": None},
        "mae_included": None,
        "mae_excluded": None,
        "baseline_mae": None,
        "date_summary": date_summary,
        "train_df": train_df,
        "errors": errors,
    }
    if len(train_df) < 10:
        return empty

    max_date = train_df["_date"].max()
    train_part = train_df[train_df["_date"] != max_date]
    test_part = train_df[train_df["_date"] == max_date]

    if train_part.empty or test_part.empty:
        return empty

    # 포함 버전: 전체 train_part 그대로 학습
    pipes_included = _fit_models(train_part)
    mae_included = _eval_models(pipes_included, test_part)

    # 제외 버전: 학습셋에서만 이상치(지연 180분 이상) 제거 (holdout은 동일하게 유지해 공정 비교)
    train_part_excl = train_part[train_part["delay_min"] < OUTLIER_DELAY_THRESHOLD_MIN]
    if len(train_part_excl) >= 5:
        pipes_excluded = _fit_models(train_part_excl)
        mae_excluded = _eval_models(pipes_excluded, test_part)
    else:
        mae_excluded = {"lr": None, "rf": None, "xgb": None}

    baseline_mae = test_part["delay_min"].abs().mean()

    return {
        "models": pipes_included,
        "mae_included": mae_included,
        "mae_excluded": mae_excluded,
        "baseline_mae": baseline_mae,
        "date_summary": date_summary,
        "train_df": train_df,
        "errors": errors,
    }


def fetch_today_live(key: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    today_str = datetime.now().strftime("%Y%m%d")
    rows = []
    errors = []
    for dep, arr in ROUTES:
        items, err = fetch_arrivals(today_str, arr, dep, key)
        if err:
            errors.append(f"[오늘 {dep}->{arr}] {err}")
            continue
        for it in items:
            it = dict(it)
            it["_date"] = today_str
            it["_direction"] = f"{dep}->{arr}"
            rows.append(it)

    if not rows:
        return pd.DataFrame(), pd.DataFrame(), errors

    df = pd.DataFrame(rows)
    df = df.rename(columns={c: c.lower() for c in df.columns})

    required = {"scheduledatetime", "estimateddatetime", "rmkkor", "flightid", "airline"}
    missing = required - set(df.columns)
    if missing:
        errors.append(f"오늘자 응답에 예상 필드가 없습니다 (누락: {sorted(missing)})")
        return pd.DataFrame(), pd.DataFrame(), errors

    df["scheduled_dt"] = df["scheduledatetime"].apply(_parse_dt)
    df["estimated_dt"] = df["estimateddatetime"].apply(_parse_dt)
    df["direction"] = df["_direction"]
    df["sched_hour"] = df["scheduled_dt"].dt.hour
    df["dow"] = df["scheduled_dt"].dt.dayofweek

    arrived = df[df["rmkkor"].astype(str).str.strip() == "도착"].copy()
    not_arrived = df[df["rmkkor"].astype(str).str.strip() != "도착"].copy()

    if not arrived.empty:
        arrived["delay_min"] = (arrived["estimated_dt"] - arrived["scheduled_dt"]).dt.total_seconds() / 60.0

    if not not_arrived.empty:
        # 아직 도착 전이라도 estimateddatetime이 공지돼 있으면 "현재 시점 기준 변경 지연"을 계산해 둔다.
        # (지연 공지가 없으면 estimated_dt == scheduled_dt라 0이 됨)
        not_arrived["delay_min"] = (
            (not_arrived["estimated_dt"] - not_arrived["scheduled_dt"]).dt.total_seconds() / 60.0
        )

    return arrived, not_arrived, errors


MODEL_COLS = [("lr", "선형회귀"), ("rf", "RandomForest"), ("xgb", "XGBoost")]


def predict_eta(models: dict, not_arrived_df: pd.DataFrame, arrived_df: pd.DataFrame) -> pd.DataFrame:
    if not_arrived_df.empty:
        return not_arrived_df

    out = not_arrived_df.sort_values("scheduled_dt").copy()

    # 편명을 정규화하고, app.py/collect_eta.py와 공유하는 통합 키(날짜+편명+출발+도착)를 부여
    out["flightid"] = out["flightid"].apply(normalize_flight_id)
    dep_arr = out["_direction"].str.split("->", expand=True)
    out["flight_key"] = [
        build_flight_key(date_str, fid, dep, arr)
        for date_str, fid, dep, arr in zip(out["_date"], out["flightid"], dep_arr[0], dep_arr[1])
    ]

    # 같은 날 같은 항공사의 "직전편 지연(분)" — 직전편이 이미 도착했으면 실제 지연,
    # 아직 도착 전이면 예측 시점까지 공지된 estimateddatetime 기준 지연(변경 없으면 0)을 사용.
    # (결항편은 지연 의미가 없으므로 참조 대상에서 제외)
    ref_pool = pd.concat([arrived_df, not_arrived_df[not_arrived_df["rmkkor"].astype(str).str.strip() != "결항"]])
    prev_delay = []
    if ref_pool.empty:
        prev_delay = [0.0] * len(out)
    else:
        ref_sorted = ref_pool.sort_values("scheduled_dt")
        for _, row in out.iterrows():
            same_airline = ref_sorted[
                (ref_sorted["airline"] == row["airline"]) & (ref_sorted["scheduled_dt"] < row["scheduled_dt"])
            ]
            if same_airline.empty:
                prev_delay.append(0.0)
            else:
                val = same_airline.iloc[-1]["delay_min"]
                prev_delay.append(float(val) if pd.notna(val) else 0.0)

    out["prev_delay"] = prev_delay

    has_models = all(models.get(key) is not None for key, _ in MODEL_COLS)
    if has_models:
        X = out[FEATURE_CAT + FEATURE_NUM]
        for key, _ in MODEL_COLS:
            pred_delay = models[key].predict(X)
            out[f"eta_{key}"] = out["scheduled_dt"] + pd.to_timedelta(pred_delay, unit="m")
    else:
        for key, _ in MODEL_COLS:
            out[f"eta_{key}"] = pd.NaT

    # SkyWatch ETA: airplanes.live/OpenSky 실시간 위치 기반 (매칭 안 되면 None)
    aircraft_list = get_live_aircraft()
    sky_eta = []
    for _, row in out.iterrows():
        dep_code, arr_code = row["_direction"].split("->")
        sky_eta.append(calc_skywatch_eta(row["flightid"], dep_code, arr_code, aircraft_list))
    out["eta_skywatch"] = sky_eta

    return out


def _fmt_time(dt) -> str:
    if dt is None:
        return "-"
    try:
        if pd.isna(dt):
            return "-"
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(dt).strftime("%H:%M")


@st.fragment(run_every="60s")
def render_live_table(models: dict):
    arrived_today, not_arrived_today, errors = fetch_today_live(DATA_GO_KR_KEY)

    st.caption(f"마지막 갱신: {datetime.now().strftime('%H:%M:%S')} (60초마다 자동 새로고침)")

    if errors:
        with st.expander("API 진단 메시지 (실시간 조회)", expanded=True):
            for e in errors:
                st.write("- " + e)

    if not_arrived_today.empty:
        st.info("현재 조회된(아직 도착하지 않은) 오늘자 운항편이 없습니다.")
        return

    pred_df = predict_eta(models, not_arrived_today, arrived_today)

    display = pd.DataFrame(
        {
            "편명": pred_df["flightid"],
            "항공사": pred_df["airline"],
            "방향": pred_df["direction"],
            "예정": pred_df["scheduled_dt"].apply(_fmt_time),
            "SkyWatch ETA": pred_df["eta_skywatch"].apply(_fmt_time),
            "선형회귀 ETA": pred_df["eta_lr"].apply(_fmt_time),
            "RandomForest ETA": pred_df["eta_rf"].apply(_fmt_time),
            "XGBoost ETA": pred_df["eta_xgb"].apply(_fmt_time),
            "공공데이터 ETA": pred_df["estimated_dt"].apply(_fmt_time),
        }
    )

    st.dataframe(display, width="stretch", hide_index=True)
    st.caption(
        "SkyWatch ETA는 airplanes.live/OpenSky 실시간 위치 기반 추정치로, 해당 편의 실시간 신호를 "
        "찾지 못하면 '-'로 표시됩니다 (지상 대기·커버리지 밖 등)."
    )


# ── 메인 ──
def main():
    st.set_page_config(page_title="SkyWatch ETA Demo", page_icon="✈️", layout="wide")

    st.markdown(
        """
        <div style="background:#fff3cd;border:1px solid #ffe69c;border-radius:8px;
                    padding:10px 16px;margin-bottom:16px;color:#664d03;font-weight:600;">
        ⚠️ 프로토타입: 최근 3일 데이터로 학습한 간이 모델이며 본 연구 모델이 아님
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title("✈️ 김포 ↔ 제주 ETA 비교 데모")

    if not DATA_GO_KR_KEY:
        st.error(".env 파일에 DATA_GO_KR_KEY가 설정되어 있지 않습니다.")
        return

    today_str = datetime.now().strftime("%Y%m%d")
    result = train_models(DATA_GO_KR_KEY, today_str)
    models = result["models"]
    mae_included = result["mae_included"]
    mae_excluded = result["mae_excluded"]
    baseline_mae = result["baseline_mae"]
    date_summary = result["date_summary"]
    train_df = result["train_df"]
    train_errors = result["errors"]

    col1, col2, col3 = st.columns(3)
    if mae_included is not None:
        col1.metric("선형회귀 MAE (분)", f"{mae_included['lr']:.1f}")
        col2.metric("RandomForest MAE (분)", f"{mae_included['rf']:.1f}")
        col3.metric("XGBoost MAE (분)", f"{mae_included['xgb']:.1f}")
    else:
        col1.metric("선형회귀 MAE (분)", "N/A")
        col2.metric("RandomForest MAE (분)", "N/A")
        col3.metric("XGBoost MAE (분)", "N/A")
        st.warning(
            f"학습 데이터가 부족해 모델을 학습하지 못했습니다 (확보된 '도착' 레코드: {len(train_df)}건). "
            "아래 진단 메시지를 확인하세요."
        )

    if train_errors:
        with st.expander("API 진단 메시지 (학습 데이터 수집)", expanded=(mae_included is None)):
            for e in train_errors:
                st.write("- " + e)

    # ── 날짜별 요약 (12/5 등 특정 날짜에 지연이 몰렸는지 확인용) ──
    st.subheader("학습 데이터 날짜별 요약 (D-3 ~ D-1)")
    if not date_summary.empty:
        st.dataframe(date_summary, width="stretch", hide_index=True)
        worst = date_summary.loc[date_summary["평균지연(분)"].idxmax()] if date_summary["평균지연(분)"].notna().any() else None
        if worst is not None:
            st.caption(
                f"평균 지연이 가장 큰 날짜: {worst['날짜']} (평균 {worst['평균지연(분)']}분, "
                f"30분 이상 지연 비율 {worst['30분이상지연비율(%)']}%) — 특정 날짜 쏠림 여부를 직접 비교해 보세요."
            )
    else:
        st.info("날짜별 요약을 계산할 데이터가 없습니다.")

    # ── 이상치 포함/제외 MAE 비교 + 예정시각 기준(Schedule) 베이스라인 ──
    st.subheader(f"이상치(지연 {OUTLIER_DELAY_THRESHOLD_MIN}분 이상) 포함/제외 MAE 비교")
    if mae_included is not None:
        compare_rows = []
        for key, label in MODEL_COLS:
            compare_rows.append(
                {
                    "모델": label,
                    "이상치 포함 MAE(분)": round(mae_included[key], 1),
                    "이상치 제외 MAE(분)": round(mae_excluded[key], 1) if mae_excluded.get(key) is not None else "N/A",
                }
            )
        compare_rows.append(
            {
                "모델": "예정시각 기준(Schedule, 베이스라인)",
                "이상치 포함 MAE(분)": round(baseline_mae, 1),
                "이상치 제외 MAE(분)": round(baseline_mae, 1),
            }
        )
        st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)
        st.caption(
            "'이상치 제외'는 학습 데이터에서만 지연 180분 이상인 편을 제거하고 다시 학습한 결과이며, "
            "평가(holdout)는 두 버전 모두 동일한(이상치를 포함한) 실제 데이터로 수행했습니다. "
            "'예정시각 기준(Schedule)' 행은 추가 보정 없이 '예정시각 그대로'를 예측값으로 쓸 때의 MAE(=|실제−예정| 평균)로, "
            "학습 여부와 무관해 두 열의 값이 동일합니다. 결항편은 실제 도착시각이 없어 애초에 학습/평가 대상에서 제외됩니다."
        )
    else:
        st.info("모델이 학습되지 않아 이상치 포함/제외 비교를 계산할 수 없습니다.")

    if not train_df.empty:
        with st.expander(f"학습 데이터 미리보기 (총 {len(train_df)}건)"):
            st.dataframe(
                train_df[["_date", "_direction", "airline", "flightid", "scheduled_dt", "estimated_dt", "delay_min"]],
                width="stretch",
            )

    st.subheader("실시간 비교 테이블")
    render_live_table(models)


if __name__ == "__main__":
    main()
