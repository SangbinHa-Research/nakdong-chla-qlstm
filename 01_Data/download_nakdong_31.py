#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""낙동강 수질자동측정망 31개소의 시간별 원자료를 내려받는다.

기본 실행은 국립환경과학원 물환경정보시스템의 공식 조회 경로를 사용한다.
공공데이터포털 OpenAPI는 공급자 서버의 반복적인 SERVICETIMEOUT_ERROR 때문에
기본 경로에서 제외했으며, 필요할 때만 ``--source api``로 선택할 수 있다.

연구자료 처리 원칙
-----------------
- 2012-07-01 00시부터 2026-06-30 23시까지 월 단위로 조회한다.
- 측정소별 제공 항목을 공식 시스템에서 동적으로 조회한다.
- ND, -999, 빈 값 등 원자료 표현을 임의로 변환하거나 대체하지 않는다.
- 센서 병합, 보간, 이상치 제거, 단위 변환을 하지 않는다.
- 최종 CSV의 1행은 ``한글명 (단위) [코드]`` 형식으로 기록한다.
- 다운로드가 중단되면 완료된 월은 체크포인트에서 자동으로 이어받는다.
"""

from __future__ import annotations

import argparse
import calendar
import html
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote

import pandas as pd
import requests


# 고정 연구 범위
REQUEST_START = datetime(2012, 7, 1, 0, 0, 0)
REQUEST_END = datetime(2026, 6, 30, 23, 59, 59)

STATIONS: list[tuple[str, str]] = [
    ("S02001", "성서"),
    ("S02002", "고령"),
    ("S02003", "왜관"),
    ("S02004", "강창"),
    ("S02005", "적포"),
    ("S02006", "청암"),
    ("S02007", "칠서"),
    ("S02008", "창암"),
    ("S02009", "다산"),
    ("S02010", "남천"),
    ("S02011", "안동"),
    ("S02012", "해평"),
    ("S02013", "진주"),
    ("S02014", "풍양"),
    ("S02015", "칠곡"),
    ("S02017", "상동"),
    ("S02018", "봉화"),
    ("S02019", "구미"),
    ("S02020", "신암"),
    ("S02021", "도개"),
    ("S02022", "회상"),
    ("S02023", "안동댐하류"),
    ("S02024", "남강"),
    ("S02030", "감천"),
    ("S02055", "밀양"),
    ("S02056", "양산"),
    ("S02057", "내성천"),
    ("S02058", "위천"),
    ("S02059", "의령"),
    ("S02060", "회천"),
    ("S02061", "청도천"),
]

if len(STATIONS) != 31 or len({code for code, _ in STATIONS}) != 31:
    raise RuntimeError("내부 설정 오류: 서로 다른 측정소 코드 31개가 필요합니다.")

CODE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NAKDONG_DATA", CODE.parent / "Zenodo2")).resolve()
WORK = Path(os.environ.get("NAKDONG_OUT", CODE.parent / "runs" / "preparation")).resolve()
SCRIPT_DIR = (WORK / "download_31").resolve()
CHECKPOINT_ROOT = SCRIPT_DIR / ".nakdong31_checkpoints"

WEB_BASE_URL = "https://water.nier.go.kr"
WEB_ITEM_URL = f"{WEB_BASE_URL}/web/autoMeasure/list/selItemList"
WEB_DATA_URL = f"{WEB_BASE_URL}/web/autoMeasure/confirm/toastList"
WEB_META_URL = f"{WEB_BASE_URL}/web/viewInfo/listJson"
API_URL = (
    "https://apis.data.go.kr/1480523/"
    "WaterQualityService/getRealTimeWaterQualityList"
)

CONNECT_TIMEOUT_SECONDS = 15
READ_TIMEOUT_SECONDS = 120
MAX_RETRIES = 5
BASE_BACKOFF_SECONDS = 2.0
INTER_REQUEST_DELAY_SECONDS = 0.05
MAX_RESPONSE_BYTES = 100 * 1024 * 1024

IDENTIFIER_COLUMNS = ["WQAMN_CODE", "WQAMN_NM", "WQAMN_ENG_NM", "MESURE_DT"]
IDENTIFIER_LABELS = {
    "WQAMN_CODE": "수질자동측정망 코드",
    "WQAMN_NM": "측정소명",
    "WQAMN_ENG_NM": "측정소 영문명",
    "MESURE_DT": "측정일(시)",
    "siteId": "수질자동측정망 코드",
    "siteName": "측정소명",
    "msrDate": "측정일(시)",
}

# --source api 전용 보조 표기다. 기본 web 경로는 공식 메타데이터의 단위를 쓴다.
M_CODE_LABELS = {
    "M01": "통신상태",
    "M02": "수온1 (℃)",
    "M03": "수소이온농도1",
    "M04": "전기전도도1 (μS/cm)",
    "M05": "용존산소1 (mg/L)",
    "M06": "총유기탄소1 (mg/L)",
    "M12": "염화메틸렌",
    "M13": "1.1.1-트리클로로에테인",
    "M14": "벤젠",
    "M15": "사염화탄소",
    "M16": "트리클로로에틸렌",
    "M17": "톨루엔",
    "M18": "테트라클로로에틸렌",
    "M19": "에틸벤젠",
    "M20": "m,p-자일렌",
    "M21": "o-자일렌",
    "M22": "[ECD]염화메틸렌",
    "M23": "[ECD]1.1.1-트리클로로에테인",
    "M24": "[ECD]사염화탄소",
    "M25": "[ECD]트리클로로에틸렌",
    "M26": "[ECD]테트라클로로에틸렌",
    "M27": "총질소 (mg/L)",
    "M28": "총인 (mg/L)",
    "M29": "클로로필-a (mg/m³)",
    "M35": "인산염인 (mg/L)",
    "M36": "암모니아성질소 (mg/L)",
    "M37": "질산성질소 (mg/L)",
    "M38": "수온2 (℃)",
    "M39": "수소이온농도2",
    "M40": "전기전도도2 (μS/cm)",
    "M41": "용존산소2 (mg/L)",
    "M69": "수온3 (℃)",
    "M70": "수소이온농도3",
    "M71": "전기전도도3 (μS/cm)",
    "M72": "용존산소3 (mg/L)",
    "M73": "탁도3 (NTU)",
    "M74": "카드뮴",
    "M75": "납",
    "M76": "구리",
    "M77": "아연",
    "M78": "탁도",
    "M79": "탁도1 (NTU)",
    "M80": "탁도2 (NTU)",
    "M81": "총유기탄소2 (mg/L)",
    "M100": "탁도2 (NTU)",
}


def iter_month_windows(start: datetime, end: datetime) -> Iterable[tuple[datetime, datetime]]:
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        first = datetime(year, month, 1)
        last = datetime(year, month, calendar.monthrange(year, month)[1], 23, 59, 59)
        yield max(first, start), min(last, end)
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1


def clean_official_label(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<\s*/?\s*br\s*/?\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def source_code(column_header: Any) -> str:
    """사람용 헤더에서도 마지막 [원본코드]를 복원한다."""
    text = str(column_header)
    match = re.search(r"\[([^\[\]]+)\]\s*$", text)
    return match.group(1) if match else text


def is_measurement_code(code: str) -> bool:
    upper = code.upper()
    return upper.startswith("IEM_") or bool(re.fullmatch(r"M\d+", upper))


def station_output_path(site_id: str, station_name: str) -> Path:
    return SCRIPT_DIR / f"{site_id}_{station_name}_20120701_20260630.csv"


def checkpoint_path(source: str, site_id: str, start_dt: datetime) -> Path:
    return CHECKPOINT_ROOT / source / site_id / f"{start_dt:%Y%m}.json"


def write_json_atomically(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_checkpoint(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        return None
    return value


def remove_station_checkpoints(source: str, site_id: str) -> None:
    directory = CHECKPOINT_ROOT / source / site_id
    if not directory.exists():
        return
    for path in directory.glob("*.json"):
        path.unlink()
    for path in directory.glob("*.tmp"):
        path.unlink()
    try:
        directory.rmdir()
        directory.parent.rmdir()
        CHECKPOINT_ROOT.rmdir()
    except OSError:
        pass


def parse_measurement_dates(series: pd.Series) -> pd.Series:
    as_text = series.astype("string").str.strip()
    parsed = pd.to_datetime(as_text, format="%Y-%m-%d %Hh", errors="coerce")
    missing = parsed.isna() & as_text.notna() & as_text.ne("")
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(as_text.loc[missing], errors="coerce")
    return parsed


class JsonHTTPClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 Nakdong31ResearchDownloader/2.0",
                "Accept": "application/json, text/plain, */*",
                "Referer": f"{WEB_BASE_URL}/web/autoMeasure/confirm?pMENU_NO=7",
            }
        )

    def close(self) -> None:
        self.session.close()

    def post_json(self, url: str, data: Any, context: str) -> dict[str, Any]:
        last_error: str | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.session.post(
                    url,
                    data=data,
                    timeout=(CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS),
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(
                        f"일시적 HTTP {response.status_code}", response=response
                    )
                response.raise_for_status()
                if len(response.content) > MAX_RESPONSE_BYTES:
                    raise RuntimeError(
                        f"응답 크기가 안전 한도 {MAX_RESPONSE_BYTES:,} bytes를 넘었습니다."
                    )
                payload = response.json()
                if not isinstance(payload, dict):
                    raise RuntimeError(f"JSON 최상위 형식이 dict가 아닙니다: {type(payload).__name__}")
                return payload
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = type(exc).__name__
                if attempt == MAX_RETRIES:
                    break
                print(f"    RETRY {attempt}/{MAX_RETRIES} | {context} | {type(exc).__name__}")
                time.sleep(BASE_BACKOFF_SECONDS * attempt)
        raise RuntimeError(
            f"{MAX_RETRIES}회 요청 후에도 실패했습니다 | {context} | {last_error}"
        )


class NIERWebClient(JsonHTTPClient):
    source_name = "web"

    def get_station_items(self, site_id: str) -> list[dict[str, Any]]:
        payload = self.post_json(
            WEB_ITEM_URL,
            {"code": site_id, "ATTR_2": "2"},
            f"측정항목 조회 {site_id}",
        )
        items = payload.get("itemData")
        if not isinstance(items, list) or not items:
            raise RuntimeError(f"{site_id}: 공식 시스템의 측정항목 목록이 비어 있습니다.")
        result = [row for row in items if isinstance(row, dict) and row.get("IEM_NM")]
        if not result:
            raise RuntimeError(f"{site_id}: 유효한 IEM 항목코드를 찾지 못했습니다.")
        return result

    def get_column_labels(self, item_codes: list[str]) -> dict[str, str]:
        payload = self.post_json(
            WEB_META_URL,
            {
                "querySn": "68",
                "queryTp": "autoMe",
                "mesureItems": "@@".join(item_codes),
            },
            "공식 열 이름/단위 조회",
        )
        rows = payload.get("list")
        if not isinstance(rows, list):
            raise RuntimeError("공식 열 이름/단위 응답에 list가 없습니다.")
        labels: dict[str, str] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            code = str(row.get("COLUMN_ENG_NM") or "").strip()
            label = clean_official_label(row.get("COLUMN_NM"))
            if code and label and label != "1":
                labels.setdefault(code, label)
        labels.update(IDENTIFIER_LABELS)
        return labels

    def download_month(
        self, site_id: str, start_dt: datetime, end_dt: datetime
    ) -> list[dict[str, Any]]:
        payload = self.post_json(
            WEB_DATA_URL,
            {
                "pMENU_NO": "7",
                "page": "1",
                "ATTR_2": start_dt.strftime("%Y%m%d"),
                "ATTR_3": end_dt.strftime("%Y%m%d"),
                "querySn": "68",
                "queryTp": "autoMe",
                "confirmNum": "2",
                "station_code": site_id,
                "pageSize": "100000",
            },
            f"{site_id} {start_dt:%Y-%m}",
        )
        rows = payload.get("list")
        if rows is None:
            raise RuntimeError(f"{site_id} {start_dt:%Y-%m}: 응답에 list가 없습니다.")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise RuntimeError(f"{site_id} {start_dt:%Y-%m}: 잘못된 list 형식입니다.")
        return rows


class NIERAPIClient:
    """공공데이터포털 API용 선택 경로. 기본 실행에서는 사용하지 않는다."""

    source_name = "api"

    def __init__(self, service_key: str) -> None:
        self.service_key = service_key
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Nakdong31ResearchDownloader/2.0",
                "Accept": "application/json, application/xml, text/plain, */*",
            }
        )

    def close(self) -> None:
        self.session.close()

    def get_station_items(self, site_id: str) -> list[dict[str, Any]]:
        return []

    def get_column_labels(self, item_codes: list[str]) -> dict[str, str]:
        labels = dict(IDENTIFIER_LABELS)
        labels.update(M_CODE_LABELS)
        return labels

    def download_month(
        self, site_id: str, start_dt: datetime, end_dt: datetime
    ) -> list[dict[str, Any]]:
        all_rows: list[dict[str, Any]] = []
        page_no = 1
        total_count: int | None = None
        while True:
            rows, returned_total = self._request_page(site_id, start_dt, end_dt, page_no)
            if total_count is None:
                total_count = returned_total
            all_rows.extend(rows)
            if total_count is not None and len(all_rows) >= total_count:
                break
            if not rows or (total_count is None and len(rows) < 1000):
                break
            page_no += 1
            if page_no > 100000:
                raise RuntimeError("API 페이지 수 안전 한도를 넘었습니다.")
        if total_count is not None and len(all_rows) != total_count:
            raise RuntimeError(
                f"API 페이지 합계 불일치: totalCount={total_count}, 수집={len(all_rows)}"
            )
        return all_rows

    def _request_page(
        self, site_id: str, start_dt: datetime, end_dt: datetime, page_no: int
    ) -> tuple[list[dict[str, Any]], int | None]:
        params = {
            "ServiceKey": self.service_key,
            "pageNo": str(page_no),
            "numOfRows": "1000",
            "resultType": "JSON",
            "siteId": site_id,
            "startDate": start_dt.strftime("%Y%m%d%H%M%S"),
            "endDate": end_dt.strftime("%Y%m%d%H%M%S"),
        }
        context = f"API {site_id} {start_dt:%Y-%m} page={page_no}"
        last_error: str | None = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.session.get(
                    API_URL,
                    params=params,
                    timeout=(CONNECT_TIMEOUT_SECONDS, 60),
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(
                        f"일시적 HTTP {response.status_code}", response=response
                    )
                response.raise_for_status()
                try:
                    payload = response.json()
                except ValueError:
                    self._raise_xml_error(response.text)
                    raise RuntimeError(f"JSON이 아닌 응답: {response.text[:300]!r}")
                response_root = self._ci_get(payload, "response")
                if not isinstance(response_root, dict):
                    response_root = payload
                header = self._ci_get(response_root, "header") or {}
                body = self._ci_get(response_root, "body") or {}
                code = str(self._ci_get(header, "resultCode") or "").strip().zfill(2)
                message = str(self._ci_get(header, "resultMsg") or "").strip()
                if code != "00":
                    raise RuntimeError(f"API 오류 resultCode={code}, resultMsg={message}")
                rows = self._extract_items(body)
                total_value = self._ci_get(body, "totalCount")
                total = int(total_value) if total_value not in (None, "") else None
                return rows, total
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = type(exc).__name__
                if attempt == MAX_RETRIES:
                    break
                print(f"    RETRY {attempt}/{MAX_RETRIES} | {context} | {type(exc).__name__}")
                time.sleep(BASE_BACKOFF_SECONDS * attempt)
        raise RuntimeError(f"{MAX_RETRIES}회 요청 후에도 실패했습니다 | {context} | {last_error}")

    @staticmethod
    def _ci_get(mapping: Any, wanted: str) -> Any:
        if not isinstance(mapping, dict):
            return None
        for key, value in mapping.items():
            if str(key).lower() == wanted.lower():
                return value
        return None

    @classmethod
    def _extract_items(cls, body: dict[str, Any]) -> list[dict[str, Any]]:
        container = cls._ci_get(body, "items")
        if container in (None, ""):
            return []
        if isinstance(container, list):
            return [row for row in container if isinstance(row, dict)]
        if isinstance(container, dict):
            item = cls._ci_get(container, "item")
            if isinstance(item, list):
                return [row for row in item if isinstance(row, dict)]
            if isinstance(item, dict):
                return [item]
        raise RuntimeError(f"API items 형식을 해석할 수 없습니다: {type(container).__name__}")

    @staticmethod
    def _raise_xml_error(text: str) -> None:
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return
        values = {node.tag.split("}")[-1]: (node.text or "").strip() for node in root.iter()}
        reason = values.get("returnReasonCode") or values.get("resultCode") or ""
        message = values.get("returnAuthMsg") or values.get("errMsg") or values.get("resultMsg") or ""
        if reason or message:
            raise RuntimeError(f"API XML 오류 code={reason}, message={message}")


def load_service_key() -> str:
    raw = (os.getenv("DATA_GO_KR_API_KEY") or "").strip()
    if not raw:
        raise RuntimeError(
            "환경 변수 DATA_GO_KR_API_KEY를 찾지 못했습니다. "
            "기본 web 실행에는 API 키가 필요하지 않습니다."
        )
    return unquote(raw)


def find_raw_column(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    wanted = {candidate.lower() for candidate in candidates}
    for column in df.columns:
        if source_code(column).lower() in wanted:
            return str(column)
    return None


def validate_and_prepare(
    records: list[dict[str, Any]], site_id: str, preferred_item_codes: list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not records:
        raise RuntimeError(f"{site_id}: 전체 연구기간에 반환된 자료가 없습니다.")
    df = pd.json_normalize(records, sep=".")
    if df.empty:
        raise RuntimeError(f"{site_id}: 정규화한 자료가 비어 있습니다.")
    site_column = find_raw_column(df, ["WQAMN_CODE", "siteId"])
    date_column = find_raw_column(df, ["MESURE_DT", "msrDate"])
    if site_column is None:
        raise RuntimeError(f"{site_id}: 응답에서 측정소 코드 열을 찾지 못했습니다.")
    if date_column is None:
        raise RuntimeError(f"{site_id}: 응답에서 측정일 열을 찾지 못했습니다.")
    returned_ids = {
        str(value).strip()
        for value in df[site_column].dropna().tolist()
        if str(value).strip()
    }
    if returned_ids != {site_id}:
        raise RuntimeError(f"{site_id}: 다른 측정소 자료가 섞였습니다: {sorted(returned_ids)}")
    before = len(df)
    df = df.drop_duplicates(keep="first").copy()
    parsed = parse_measurement_dates(df[date_column])
    valid_dates = parsed.dropna()
    if valid_dates.empty:
        raise RuntimeError(f"{site_id}: 측정일을 하나도 해석하지 못했습니다.")
    outside = valid_dates[(valid_dates < pd.Timestamp(REQUEST_START)) | (valid_dates > pd.Timestamp(REQUEST_END))]
    if not outside.empty:
        raise RuntimeError(f"{site_id}: 요청 범위 밖의 측정일이 포함되었습니다.")
    df["__sort_date__"] = parsed
    df = df.sort_values("__sort_date__", kind="stable", na_position="last")
    df = df.drop(columns="__sort_date__").reset_index(drop=True)
    raw_columns = [str(column) for column in df.columns]
    ordered: list[str] = []
    for code in IDENTIFIER_COLUMNS + preferred_item_codes:
        if code in raw_columns and code not in ordered:
            ordered.append(code)
    for column in raw_columns:
        if column not in ordered:
            ordered.append(column)
    df = df.reindex(columns=ordered)
    measurement_codes = [column for column in ordered if is_measurement_code(column)]
    return df, {
        "siteId": site_id,
        "rows": len(df),
        "duplicates_removed": before - len(df),
        "first": str(valid_dates.min()),
        "last": str(valid_dates.max()),
        "measurement_codes": measurement_codes,
        "measurement_count": len(measurement_codes),
        "unparseable_dates": int(parsed.isna().sum()),
    }


def humanize_headers(
    df: pd.DataFrame,
    official_labels: dict[str, str],
    item_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    item_names = {
        str(row.get("IEM_NM")): clean_official_label(row.get("IEM_KOR_NM"))
        for row in item_rows
        if row.get("IEM_NM")
    }
    renamed: dict[str, str] = {}
    for column in df.columns:
        code = str(column)
        label = official_labels.get(code) or item_names.get(code) or M_CODE_LABELS.get(code)
        renamed[code] = f"{label} [{code}]" if label else code
    if len(set(renamed.values())) != len(renamed):
        raise RuntimeError("사람용 CSV 열 이름이 중복됩니다.")
    return df.rename(columns=renamed)


def write_csv_atomically(df: pd.DataFrame, site_id: str, station_name: str) -> Path:
    final_path = station_output_path(site_id, station_name)
    temporary = final_path.with_name(f".{final_path.name}.tmp")
    try:
        df.to_csv(temporary, index=False, encoding="utf-8-sig")
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise RuntimeError("임시 CSV가 올바르게 기록되지 않았습니다.")
        os.replace(temporary, final_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return final_path


def existing_output_is_usable(site_id: str, station_name: str) -> bool:
    path = station_output_path(site_id, station_name)
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        sample = pd.read_csv(path, encoding="utf-8-sig", nrows=20, dtype=str)
    except Exception:
        return False
    site_column = find_raw_column(sample, ["WQAMN_CODE", "siteId"])
    date_column = find_raw_column(sample, ["MESURE_DT", "msrDate"])
    has_human_headers = any(re.search(r"\[[^\[\]]+\]\s*$", str(c)) for c in sample.columns)
    if not site_column or not date_column or not has_human_headers or sample.empty:
        return False
    ids = {str(value).strip() for value in sample[site_column].dropna()}
    return ids == {site_id}


def download_station(
    client: NIERWebClient | NIERAPIClient, site_id: str, station_name: str
) -> dict[str, Any]:
    print()
    print("=" * 78)
    print(f"STATION START | {site_id} | {station_name} | SOURCE={client.source_name.upper()}")
    print("=" * 78)
    item_rows = client.get_station_items(site_id)
    item_codes = [str(row["IEM_NM"]) for row in item_rows if row.get("IEM_NM")]
    if item_codes:
        print(f"  공식 제공 측정항목: {len(item_codes)}개")
    all_records: list[dict[str, Any]] = []
    windows = list(iter_month_windows(REQUEST_START, REQUEST_END))
    for index, (start_dt, end_dt) in enumerate(windows, start=1):
        saved_path = checkpoint_path(client.source_name, site_id, start_dt)
        monthly = read_checkpoint(saved_path)
        checkpoint_used = monthly is not None
        if monthly is None:
            monthly = client.download_month(site_id, start_dt, end_dt)
            write_json_atomically(saved_path, monthly)
            time.sleep(INTER_REQUEST_DELAY_SECONDS)
        all_records.extend(monthly)
        marker = "checkpoint" if checkpoint_used else "download"
        print(
            f"  [{index:03d}/{len(windows):03d}] {start_dt:%Y-%m} | "
            f"rows={len(monthly):,} | total={len(all_records):,} | {marker}"
        )
    df, summary = validate_and_prepare(all_records, site_id, item_codes)
    labels = client.get_column_labels(item_codes)
    output_df = humanize_headers(df, labels, item_rows)
    output_path = write_csv_atomically(output_df, site_id, station_name)
    remove_station_checkpoints(client.source_name, site_id)
    summary.update({"siteName": station_name, "file": output_path.name, "status": "PASS"})
    print(
        f"STATION PASS | {site_id} {station_name} | rows={summary['rows']:,} | "
        f"측정항목={summary['measurement_count']} | 파일={output_path.name}"
    )
    return summary


def final_global_qa(
    summaries: list[dict[str, Any]], failures: list[dict[str, str]]
) -> bool:
    passed = {row["siteId"] for row in summaries if row.get("status") in {"PASS", "SKIP"}}
    expected = {site_id for site_id, _ in STATIONS}
    missing_files = [
        station_output_path(site_id, name).name
        for site_id, name in STATIONS
        if not station_output_path(site_id, name).exists()
        or station_output_path(site_id, name).stat().st_size == 0
    ]
    print()
    print("=" * 78)
    print("FINAL GLOBAL QA")
    print("=" * 78)
    print(f"TOTAL STATIONS EXPECTED = {len(expected)}")
    print(f"TOTAL STATIONS PASS     = {len(passed)}")
    print(f"TOTAL STATIONS FAIL     = {len(failures)}")
    print(f"MISSING CSV FILES       = {len(missing_files)}")
    for failure in failures:
        print(f"  FAIL {failure['siteId']} {failure['siteName']} | {failure['error']}")
    for filename in missing_files:
        print(f"  MISSING {filename}")
    ok = passed == expected and not failures and not missing_files
    print("FULL_DOWNLOAD_PASS" if ok else "FULL_DOWNLOAD_FAIL")
    return ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="낙동강 수질자동측정망 31개소 시간별 원자료 다운로드"
    )
    parser.add_argument(
        "--source",
        choices=("web", "api"),
        default="web",
        help="자료 경로. 기본값 web(국립환경과학원 공식 조회 경로); api는 선택 사항",
    )
    parser.add_argument(
        "--station",
        metavar="SITE_ID",
        help="한 측정소만 실행(예: --station S02001). 생략하면 31개 전체",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="새 형식의 완성 CSV가 있으면 그 측정소를 건너뜀",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if any(SCRIPT_DIR.is_relative_to(root) for root in (CODE, DATA)):
        raise ValueError("Choose NAKDONG_OUT outside both code and data.")
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    lookup = dict(STATIONS)
    if args.station:
        requested = args.station.strip().upper()
        if requested not in lookup:
            print(f"ERROR: {requested}는 지정된 31개 측정소에 없습니다.", file=sys.stderr)
            return 2
        targets = [(requested, lookup[requested])]
    else:
        targets = STATIONS
    if args.source == "api":
        client: NIERWebClient | NIERAPIClient = NIERAPIClient(load_service_key())
        endpoint = API_URL
        key_status = "[LOADED, NOT PRINTED]"
    else:
        client = NIERWebClient()
        endpoint = WEB_DATA_URL
        key_status = "not required for official web source"
    print("=" * 78)
    print("NAKDONG 31-STATION NIER RAW DATA DOWNLOADER")
    print("=" * 78)
    print(f"Source         : {args.source.upper()}")
    print(f"Endpoint       : {endpoint}")
    print(f"Requested start: {REQUEST_START:%Y-%m-%d %H:%M:%S}")
    print(f"Requested end  : {REQUEST_END:%Y-%m-%d %H:%M:%S}")
    print(f"Stations       : {len(targets)}")
    print(f"Output dir     : {SCRIPT_DIR}")
    print(f"API key        : {key_status}")
    print("Scientific mode: RAW / NO IMPUTATION / NO SENSOR MERGING")
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    try:
        for index, (site_id, station_name) in enumerate(targets, start=1):
            print(f"\nGLOBAL PROGRESS [{index}/{len(targets)}] {site_id} {station_name}")
            if args.resume and existing_output_is_usable(site_id, station_name):
                print(f"SKIP EXISTING PASS | {site_id} {station_name}")
                summaries.append({"siteId": site_id, "siteName": station_name, "status": "SKIP"})
                continue
            try:
                summaries.append(download_station(client, site_id, station_name))
            except Exception as exc:
                failures.append({"siteId": site_id, "siteName": station_name, "error": type(exc).__name__})
                print(f"STATION FAIL | {site_id} {station_name} | {type(exc).__name__}", file=sys.stderr)
    finally:
        client.close()
    if args.station:
        if failures:
            print("SINGLE_STATION_DOWNLOAD_FAIL")
            return 1
        print("SINGLE_STATION_DOWNLOAD_PASS")
        return 0
    return 0 if final_global_qa(summaries, failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
