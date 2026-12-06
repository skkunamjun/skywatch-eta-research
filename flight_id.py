"""
공통 편명(Flight ID) 정규화 모듈 — app.py / demo_eta.py / collect_eta.py 공용.

GW API(한국공항공사)는 IATA 스타일 편명("KE1059")을 쓰고, ADS-B(airplanes.live/
OpenSky) 콜사인은 보통 ICAO 스타일("KAL1059")을 쓴다. 이 둘을 같은 편으로
매칭하려면 편명을 하나의 정규화된 형태(IATA 스타일)로 통일해야 한다.

※ ICAO_TO_IATA_PREFIX는 이 프로젝트가 실제로 조회하는 국내선 항공사 기준으로만
  채웠다. 데이터에 새 항공사 코드가 나타나면(예: 가상/신규 항공사) 실제 ADS-B
  콜사인으로 교차 확인한 뒤에만 추가할 것 — 확인되지 않은 매핑을 추측해서
  넣으면 엉뚱한 편과 잘못 매칭될 수 있다.
"""

import re

# ICAO(3자리, ADS-B 콜사인에 쓰이는 항공사 코드) -> IATA(2자리, GW API 편명에 쓰이는 코드)
# 2026-12-06 기준 데이터에서 확인된 국내선 항공사만 포함.
ICAO_TO_IATA_PREFIX = {
    "KAL": "KE",  # 대한항공
    "AAR": "OZ",  # 아시아나항공
    "JJA": "7C",  # 제주항공
    "JNA": "LJ",  # 진에어
    "TWB": "TW",  # 티웨이항공 (주의: 이 프로젝트 테스트 데이터의 "트리니티항공"도
                  #              편명 접두어 TW를 쓰지만, 실시간 위치 매칭에서는
                  #              구분하지 않고 TW 접두어로 함께 취급한다)
    "ABL": "BX",  # 에어부산
    "ASV": "RS",  # 에어서울
    "ESR": "ZE",  # 이스타항공
    # "WE": 파라타항공 — 2026-12-06 기준 GW API에 등장하지만, 매칭되는 실제 ADS-B
    #       콜사인을 찾지 못해 ICAO 코드를 확인하지 못함. 확인 전까지는 추가하지 않음.
    #       (candidate_callsigns()는 이 경우 원래 편명 문자열만 후보로 돌려준다)
}

IATA_TO_ICAO_PREFIX = {iata: icao for icao, iata in ICAO_TO_IATA_PREFIX.items()}

_ICAO_PATTERN = re.compile(r"^([A-Z]{3})(\d+)$")
_IATA_PATTERN = re.compile(r"^([A-Z0-9]{2})(\d+)$")


def icao_callsign_to_iata(callsign: str) -> str | None:
    """ICAO 스타일 콜사인(예: "KAL1059")을 IATA 편명("KE1059")으로 변환.

    알려진 ICAO 항공사 코드가 아니면 None을 반환한다(무리하게 변환하지 않음).
    """
    s = re.sub(r"\s+", "", (callsign or "").strip().upper())
    m = _ICAO_PATTERN.match(s)
    if not m:
        return None
    icao_prefix, num = m.group(1), m.group(2)
    iata_prefix = ICAO_TO_IATA_PREFIX.get(icao_prefix)
    if not iata_prefix:
        return None
    return f"{iata_prefix}{int(num)}"


def normalize_flight_id(raw: str) -> str:
    """편명을 정규화된 IATA 스타일로 통일.

    - 공백 제거, 대문자 변환
    - ICAO 콜사인이면 IATA 편명으로 변환 (icao_callsign_to_iata)
    - 번호 앞 0 제거 (예: "KE01059" -> "KE1059")
    - 알 수 없는 형식이면 공백 제거 + 대문자 처리만 한 값을 그대로 반환
    """
    s = re.sub(r"\s+", "", (raw or "").strip().upper())
    if not s:
        return s

    icao_converted = icao_callsign_to_iata(s)
    if icao_converted:
        return icao_converted

    m = _IATA_PATTERN.match(s)
    if m:
        prefix, num = m.group(1), m.group(2)
        return f"{prefix}{int(num)}"

    return s


def candidate_callsigns(flight_id: str) -> list[str]:
    """정규화된(또는 원본) IATA 편명으로부터, ADS-B 콜사인 조회에 쓸 후보 목록을 만든다.

    IATA -> ICAO 접두어로 변환한 값과, 원본 문자열(정규화만 한 값) 둘 다 후보로 둔다
    (일부 항공사/피더는 IATA 스타일 콜사인을 그대로 방송하기도 하고, ICAO 매핑이
    확인되지 않은 항공사(예: 위 파라타항공)는 원본만 후보가 된다).
    """
    normalized = normalize_flight_id(flight_id)
    m = _IATA_PATTERN.match(normalized)
    candidates = [normalized]
    if m:
        prefix, num = m.group(1), m.group(2)
        icao_prefix = IATA_TO_ICAO_PREFIX.get(prefix)
        if icao_prefix:
            candidates.append(f"{icao_prefix}{num}")
    return candidates


def build_flight_key(date_str: str, flight_id: str, dep_code: str, arr_code: str) -> str:
    """날짜 + 정규화된 IATA 편명 + 출발공항 + 도착공항으로 만든 통합 키.

    세 파일(app.py, demo_eta.py, collect_eta.py)이 같은 운항편을 가리킬 때
    이 키로 서로 비교/조인할 수 있다.
    """
    norm_id = normalize_flight_id(flight_id)
    dep = (dep_code or "").strip().upper()
    arr = (arr_code or "").strip().upper()
    return f"{date_str}_{norm_id}_{dep}-{arr}"
