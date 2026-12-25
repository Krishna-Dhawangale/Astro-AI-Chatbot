"""
Persistent SQLite API Cache & Strict API-Only Fetcher (backend/dataset/api_cache.py)
------------------------------------------------------------------------------------
Caches FreeAstrologyAPI chart and Dasha responses separately in SQLite so each
unique birth chart is calculated once and reused across all 8 questions.

Never falls back to local ephemeris.py or local Dasha calculations.
Never stores API credentials in cache records.
"""

import contextlib
import hashlib
import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

try:
    from backend.main import (
        BirthDetailsRequest,
        fetch_dasha_details_external,
        fetch_planet_positions_external,
    )
    from backend.normalize import normalize_api_response, normalize_dasha_response
except ImportError:
    from main import (
        BirthDetailsRequest,
        fetch_dasha_details_external,
        fetch_planet_positions_external,
    )
    from normalize import normalize_api_response, normalize_dasha_response


DEFAULT_CALC_CONFIG = {
    "ayanamsha": "lahiri",
    "observation_point": "topocentric",
    "house_system": "whole_sign",
    "language": "en",
}


class StrictAPICalculationError(RuntimeError):
    """Raised when the authoritative external Astrology/Dasha API fails."""
    pass


def build_api_cache_key(
    *,
    birth_date: str,
    birth_time: Optional[str],
    birth_time_known: bool,
    latitude: float,
    longitude: float,
    timezone_offset: float,
    api_provider: str,
    endpoint: str,
    calculation_config: Optional[Dict[str, Any]] = None,
    reference_datetime: Optional[str] = None,
    schema_version: str = "v1.0",
) -> str:
    cfg = calculation_config or DEFAULT_CALC_CONFIG
    payload = {
        "birth_date": birth_date,
        "birth_time": birth_time if birth_time_known else None,
        "birth_time_known": bool(birth_time_known),
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "timezone": round(float(timezone_offset), 2),
        "api_provider": api_provider,
        "endpoint": endpoint,
        "calculation_config": cfg,
        "reference_datetime": reference_datetime,
        "schema_version": schema_version,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class PersistentAPICache:
    """
    SQLite-backed cache for Astrology API charts, Dasha responses, and checkpoints.
    """

    def __init__(self, db_path: Path | str = "dataset/cache/api_cache.sqlite"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_tables(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chart_cache (
                    cache_key TEXT PRIMARY KEY,
                    birth_date TEXT NOT NULL,
                    birth_time TEXT,
                    birth_time_known INTEGER NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    timezone REAL NOT NULL,
                    api_provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    calculation_config TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    raw_response TEXT,
                    normalized_data TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    validation_result TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dasha_cache (
                    cache_key TEXT PRIMARY KEY,
                    chart_cache_key TEXT,
                    reference_datetime TEXT,
                    api_provider TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    raw_response TEXT,
                    normalized_data TEXT,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    last_processed_id TEXT,
                    completed_count INTEGER NOT NULL DEFAULT 0,
                    failed_count INTEGER NOT NULL DEFAULT 0,
                    metadata TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_chart(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM chart_cache WHERE cache_key = ? AND status = 'ok'",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            return {
                "cache_key": row["cache_key"],
                "raw_response": json.loads(row["raw_response"]) if row["raw_response"] else None,
                "normalized_data": json.loads(row["normalized_data"]) if row["normalized_data"] else None,
                "api_provider": row["api_provider"],
                "endpoint": row["endpoint"],
                "created_at": row["created_at"],
            }

    def put_chart(
        self,
        *,
        cache_key: str,
        birth_date: str,
        birth_time: Optional[str],
        birth_time_known: bool,
        latitude: float,
        longitude: float,
        timezone_offset: float,
        api_provider: str,
        endpoint: str,
        calculation_config: Dict[str, Any],
        schema_version: str,
        raw_response: Optional[Dict[str, Any]],
        normalized_data: Optional[Dict[str, Any]],
        status: str,
        error_message: Optional[str] = None,
        validation_result: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chart_cache (
                    cache_key, birth_date, birth_time, birth_time_known, latitude, longitude, timezone,
                    api_provider, endpoint, calculation_config, schema_version,
                    raw_response, normalized_data, status, error_message, validation_result,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    raw_response=excluded.raw_response,
                    normalized_data=excluded.normalized_data,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    validation_result=excluded.validation_result,
                    updated_at=excluded.updated_at
                """,
                (
                    cache_key, birth_date, birth_time, int(birth_time_known),
                    float(latitude), float(longitude), float(timezone_offset),
                    api_provider, endpoint, json.dumps(calculation_config), schema_version,
                    json.dumps(raw_response) if raw_response is not None else None,
                    json.dumps(normalized_data) if normalized_data is not None else None,
                    status, error_message,
                    json.dumps(validation_result) if validation_result is not None else None,
                    now, now,
                ),
            )
            conn.commit()

    def get_dasha(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dasha_cache WHERE cache_key = ? AND status = 'ok'",
                (cache_key,),
            ).fetchone()
            if not row:
                return None
            return {
                "cache_key": row["cache_key"],
                "raw_response": json.loads(row["raw_response"]) if row["raw_response"] else None,
                "normalized_data": json.loads(row["normalized_data"]) if row["normalized_data"] else None,
                "api_provider": row["api_provider"],
                "endpoint": row["endpoint"],
                "created_at": row["created_at"],
            }

    def put_dasha(
        self,
        *,
        cache_key: str,
        chart_cache_key: str,
        reference_datetime: Optional[str],
        api_provider: str,
        endpoint: str,
        schema_version: str,
        raw_response: Optional[Dict[str, Any]],
        normalized_data: Optional[Dict[str, Any]],
        status: str,
        error_message: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dasha_cache (
                    cache_key, chart_cache_key, reference_datetime, api_provider, endpoint,
                    schema_version, raw_response, normalized_data, status, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    raw_response=excluded.raw_response,
                    normalized_data=excluded.normalized_data,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    cache_key, chart_cache_key, reference_datetime, api_provider, endpoint,
                    schema_version,
                    json.dumps(raw_response) if raw_response is not None else None,
                    json.dumps(normalized_data) if normalized_data is not None else None,
                    status, error_message, now, now,
                ),
            )
            conn.commit()

    def save_checkpoint(
        self,
        checkpoint_id: str,
        stage: str,
        last_processed_id: str,
        completed_count: int,
        failed_count: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO checkpoints (
                    checkpoint_id, stage, last_processed_id, completed_count, failed_count, metadata, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(checkpoint_id) DO UPDATE SET
                    last_processed_id=excluded.last_processed_id,
                    completed_count=excluded.completed_count,
                    failed_count=excluded.failed_count,
                    metadata=excluded.metadata,
                    updated_at=excluded.updated_at
                """,
                (
                    checkpoint_id, stage, last_processed_id,
                    completed_count, failed_count, json.dumps(metadata or {}), now,
                ),
            )
            conn.commit()

    def load_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE checkpoint_id = ?",
                (checkpoint_id,),
            ).fetchone()
            if not row:
                return None
            return dict(row)


def fetch_strict_api_chart_and_dasha(
    *,
    cache: PersistentAPICache,
    year: int,
    month: int,
    day: int,
    birth_time_known: bool,
    hour: Optional[int],
    minute: Optional[int],
    second: int = 0,
    latitude: float,
    longitude: float,
    timezone_offset: float,
    reference_datetime: Optional[str] = None,
    max_retries: int = 3,
    min_interval_sec: float = 0.25,
    chart_fetcher: Optional[Callable[[BirthDetailsRequest], Dict[str, Any]]] = None,
    dasha_fetcher: Optional[Callable[[BirthDetailsRequest], Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]:
    """
    Strict API-only chart + Dasha retrieval with persistent SQLite caching.
    Never calls local ephemeris.py or local Dasha calculations.
    Unknown birth-time profiles raise StrictAPICalculationError because FreeAstrologyAPI
    requires hours and minutes and cannot be fabricated.
    """
    if not birth_time_known or hour is None or minute is None:
        raise StrictAPICalculationError(
            "Unknown birth-time profile cannot be queried via FreeAstrologyAPI without inventing hours/minutes."
        )

    b_date = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    b_time = f"{int(hour):02d}:{int(minute):02d}:{int(second):02d}"

    chart_key = build_api_cache_key(
        birth_date=b_date,
        birth_time=b_time,
        birth_time_known=True,
        latitude=latitude,
        longitude=longitude,
        timezone_offset=timezone_offset,
        api_provider="FreeAstrologyAPI",
        endpoint="planets/extended",
        calculation_config=DEFAULT_CALC_CONFIG,
        reference_datetime=None,
    )
    dasha_key = build_api_cache_key(
        birth_date=b_date,
        birth_time=b_time,
        birth_time_known=True,
        latitude=latitude,
        longitude=longitude,
        timezone_offset=timezone_offset,
        api_provider="FreeAstrologyAPI",
        endpoint="vimsottari/maha-dasas-and-antar-dasas",
        calculation_config=DEFAULT_CALC_CONFIG,
        reference_datetime=reference_datetime,
    )

    req = BirthDetailsRequest(
        year=int(year),
        month=int(month),
        day=int(day),
        hour=int(hour),
        minute=int(minute),
        second=int(second),
        birth_time_known=True,
        latitude=float(latitude),
        longitude=float(longitude),
        timezone=float(timezone_offset),
    )

    c_fn = chart_fetcher or fetch_planet_positions_external
    d_fn = dasha_fetcher or fetch_dasha_details_external

    # 1. Chart lookup / fetch
    cached_chart = cache.get_chart(chart_key)
    if cached_chart and cached_chart.get("normalized_data"):
        if cached_chart.get("raw_response") and not cached_chart["normalized_data"].get("houses"):
            norm_chart = normalize_api_response(cached_chart["raw_response"])
            norm_chart["birth_time_known"] = True
        else:
            norm_chart = cached_chart["normalized_data"]
        chart_cache_hit = True
    else:
        last_err = None
        raw_chart = None
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    time.sleep(min_interval_sec * (2 ** attempt))
                raw_chart = c_fn(req)
                break
            except Exception as exc:
                last_err = exc
        if raw_chart is None:
            cache.put_chart(
                cache_key=chart_key, birth_date=b_date, birth_time=b_time,
                birth_time_known=True, latitude=latitude, longitude=longitude,
                timezone_offset=timezone_offset, api_provider="FreeAstrologyAPI",
                endpoint="planets/extended", calculation_config=DEFAULT_CALC_CONFIG,
                schema_version="v1.0", raw_response=None, normalized_data=None,
                status="error", error_message=str(last_err),
            )
            raise StrictAPICalculationError(f"Chart API failed after {max_retries} retries: {last_err}")

        norm_chart = normalize_api_response(raw_chart)
        norm_chart["birth_time_known"] = True
        cache.put_chart(
            cache_key=chart_key, birth_date=b_date, birth_time=b_time,
            birth_time_known=True, latitude=latitude, longitude=longitude,
            timezone_offset=timezone_offset, api_provider="FreeAstrologyAPI",
            endpoint="planets/extended", calculation_config=DEFAULT_CALC_CONFIG,
            schema_version="v1.0", raw_response=raw_chart, normalized_data=norm_chart,
            status="ok",
        )
        chart_cache_hit = False

    # 2. Dasha lookup / fetch
    cached_dasha = cache.get_dasha(dasha_key)
    if cached_dasha and cached_dasha.get("normalized_data"):
        if cached_dasha.get("raw_response") and not cached_dasha["normalized_data"].get("mahadasha_start_date"):
            norm_dasha = normalize_dasha_response(cached_dasha["raw_response"], reference_datetime=reference_datetime)
        else:
            norm_dasha = cached_dasha["normalized_data"]
        dasha_cache_hit = True
    else:
        last_err = None
        raw_dasha = None
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    time.sleep(min_interval_sec * (2 ** attempt))
                raw_dasha = d_fn(req)
                break
            except Exception as exc:
                last_err = exc
        if raw_dasha is None:
            cache.put_dasha(
                cache_key=dasha_key, chart_cache_key=chart_key,
                reference_datetime=reference_datetime, api_provider="FreeAstrologyAPI",
                endpoint="vimsottari/maha-dasas-and-antar-dasas",
                schema_version="v1.0", raw_response=None, normalized_data=None,
                status="error", error_message=str(last_err),
            )
            raise StrictAPICalculationError(f"Dasha API failed after {max_retries} retries: {last_err}")

        norm_dasha = normalize_dasha_response(raw_dasha, reference_datetime=reference_datetime)
        cache.put_dasha(
            cache_key=dasha_key, chart_cache_key=chart_key,
            reference_datetime=reference_datetime, api_provider="FreeAstrologyAPI",
            endpoint="vimsottari/maha-dasas-and-antar-dasas",
            schema_version="v1.0", raw_response=raw_dasha, normalized_data=norm_dasha,
            status="ok",
        )
        dasha_cache_hit = False

    meta = {
        "chart_cache_key": chart_key,
        "dasha_cache_key": dasha_key,
        "chart_cache_hit": str(chart_cache_hit),
        "dasha_cache_hit": str(dasha_cache_hit),
        "chart_api_provider": "FreeAstrologyAPI",
        "dasha_api_provider": "FreeAstrologyAPI",
    }
    return norm_chart, norm_dasha, meta
