from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_FILE = DATA_DIR / "live_cache.json"
CWC_CSV = DATA_DIR / "cwc_reservoir_live.csv"
IMD_STATION_CSV = DATA_DIR / "imd_station_map.csv"
IST = timezone(timedelta(hours=5, minutes=30))
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
IMD_CURRENT_WX = "https://api.imd.gov.in/api/v1/current_wx"


@dataclass
class SourceState:
    source: str
    status: str
    updated_at: str | None
    age_minutes: float | None
    detail: str = ""


class LiveDataClient:
    """Near-real-time data adapter for JalDrishti V6.

    V6 uses an observation-first weather strategy:
    1) IMD current weather observation when a usable district/station match is available.
    2) Open-Meteo for short-range forecast/rainfall and as current-weather fallback.
    3) Disk cache if a network source temporarily fails.

    IMD documents its current-weather API at api.imd.gov.in. Access can depend on
    IMD terms/IP-whitelisting, therefore this adapter always degrades gracefully.
    Reservoir storage can be supplied through data/cwc_reservoir_live.csv or a
    JSON endpoint configured in CWC_RESERVOIR_JSON_URL.
    """

    def __init__(self, ttl_minutes: int = 10, timeout: int = 10):
        self.ttl = timedelta(minutes=ttl_minutes)
        self.timeout = timeout
        DATA_DIR.mkdir(exist_ok=True)

    @staticmethod
    def now_ist() -> datetime:
        return datetime.now(IST)

    @staticmethod
    def _norm(value: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(value or "").lower())

    @staticmethod
    def _pick(record: dict[str, Any], *names: str) -> Any:
        normalized = {LiveDataClient._norm(k): v for k, v in record.items()}
        for name in names:
            key = LiveDataClient._norm(name)
            if key in normalized and normalized[key] not in (None, "", "NA", "N/A", "--"):
                return normalized[key]
        return None

    @staticmethod
    def _float(value: Any) -> float | None:
        if value in (None, "", "NA", "N/A", "--"):
            return None
        try:
            return float(str(value).replace("%", "").strip())
        except Exception:
            return None

    def _read_cache(self) -> dict[str, Any]:
        if not CACHE_FILE.exists():
            return {}
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_cache(self, payload: dict[str, Any]) -> None:
        tmp = CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(CACHE_FILE)

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        cache = self._read_cache().get(key)
        if not cache:
            return None
        try:
            ts = datetime.fromisoformat(cache["fetched_at"])
            if self.now_ist() - ts <= self.ttl:
                return cache["payload"]
        except Exception:
            return None
        return None

    def _cache_put(self, key: str, payload: dict[str, Any]) -> None:
        all_cache = self._read_cache()
        all_cache[key] = {"fetched_at": self.now_ist().isoformat(), "payload": payload}
        self._write_cache(all_cache)

    def _stale_cache(self, key: str) -> dict[str, Any] | None:
        payload = self._read_cache().get(key, {}).get("payload")
        return dict(payload) if payload else None

    def _open_meteo(self, lat: float, lon: float, district: str = "") -> dict[str, Any]:
        key = f"openmeteo:v6:{lat:.4f}:{lon:.4f}"
        cached = self._cache_get(key)
        if cached:
            out = dict(cached)
            out["from_cache"] = True
            return out

        params = {
            "latitude": lat,
            "longitude": lon,
            "timezone": "Asia/Kolkata",
            "current": "temperature_2m,relative_humidity_2m,precipitation,rain,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,rain_sum,precipitation_probability_max",
            "past_days": 7,
            "forecast_days": 16,
        }
        try:
            r = requests.get(OPEN_METEO, params=params, timeout=self.timeout)
            r.raise_for_status()
            raw = r.json()
            current = raw.get("current", {})
            daily = raw.get("daily", {})
            dates = daily.get("time", [])
            today = self.now_ist().date().isoformat()
            future_idx = [i for i, d in enumerate(dates) if d >= today]
            past_idx = [i for i, d in enumerate(dates) if d < today]

            def vals(name: str, indices: list[int]) -> list[float]:
                arr = daily.get(name, [])
                return [float(arr[i] or 0) for i in indices if i < len(arr)]

            f_rain = vals("precipitation_sum", future_idx)
            p_rain = vals("precipitation_sum", past_idx)
            f_tmax = vals("temperature_2m_max", future_idx)
            f_tmin = vals("temperature_2m_min", future_idx)
            probs = vals("precipitation_probability_max", future_idx)
            payload = {
                "district": district,
                "source": "Open-Meteo",
                "updated_at": self.now_ist().isoformat(),
                "current_temperature_c": self._float(current.get("temperature_2m")),
                "current_humidity_pct": self._float(current.get("relative_humidity_2m")),
                "current_precipitation_mm": self._float(current.get("precipitation")),
                "current_wind_kph": self._float(current.get("wind_speed_10m")),
                "past_7d_rain_mm": round(sum(p_rain), 2),
                "forecast_rain_mm": round(sum(f_rain), 2),
                "forecast_days": max(len(future_idx), 1),
                "forecast_temp_mean_c": round((sum(f_tmax) + sum(f_tmin)) / max(2 * len(f_tmax), 1), 2),
                "max_rain_probability_pct": round(max(probs) if probs else 0, 1),
                "from_cache": False,
            }
            self._cache_put(key, payload)
            return payload
        except Exception as exc:
            stale = self._stale_cache(key)
            if stale:
                stale.update({"from_cache": True, "stale": True, "error": str(exc)})
                return stale
            return {"district": district, "source": "Open-Meteo", "updated_at": None, "error": str(exc), "offline": True}

    def _station_id_from_map(self, district: str) -> str | None:
        if not IMD_STATION_CSV.exists():
            return None
        try:
            import pandas as pd
            df = pd.read_csv(IMD_STATION_CSV, dtype=str).fillna("")
            hit = df[df["district"].str.strip().str.lower() == district.strip().lower()]
            if len(hit):
                station_id = str(hit.iloc[0].get("station_id", "")).strip()
                return station_id or None
        except Exception:
            pass
        return None

    def _parse_imd_time(self, record: dict[str, Any]) -> str | None:
        date_value = self._pick(record, "Date of Observation", "date", "Date")
        time_value = self._pick(record, "Time of Observation", "time", "Time")
        if not date_value:
            return self.now_ist().isoformat()
        # IMD documentation defines observation time as UTC. Accept HHMM / HH:MM.
        try:
            date_text = str(date_value).strip()[:10]
            raw_time = str(time_value or "00:00").strip().replace("UTC", "").strip()
            if re.fullmatch(r"\d{4}", raw_time):
                raw_time = raw_time[:2] + ":" + raw_time[2:]
            if re.fullmatch(r"\d{1,2}:\d{2}", raw_time):
                dt = datetime.fromisoformat(f"{date_text}T{raw_time}:00").replace(tzinfo=timezone.utc)
                return dt.astimezone(IST).isoformat()
            return datetime.fromisoformat(date_text).replace(tzinfo=IST).isoformat()
        except Exception:
            return self.now_ist().isoformat()

    def _imd_current(self, district: str) -> dict[str, Any]:
        key = f"imd:v6:{self._norm(district)}"
        cached = self._cache_get(key)
        if cached:
            out = dict(cached)
            out["from_cache"] = True
            return out

        station_id = self._station_id_from_map(district)
        params = {"id": station_id} if station_id else None
        try:
            r = requests.get(IMD_CURRENT_WX, params=params, timeout=self.timeout)
            r.raise_for_status()
            body = r.json()
            if isinstance(body, dict):
                records = body.get("records") or body.get("data") or body.get("result") or body.get("response") or [body]
            else:
                records = body
            if isinstance(records, dict):
                records = [records]
            records = records if isinstance(records, list) else []

            chosen = None
            if station_id and records:
                chosen = records[0]
            else:
                dnorm = self._norm(district)
                for rec in records:
                    station = self._pick(rec, "Station", "Station Name", "Station_Name", "station")
                    snorm = self._norm(station)
                    if dnorm and (dnorm == snorm or dnorm in snorm or snorm in dnorm):
                        chosen = rec
                        break
            if not chosen:
                return {"available": False, "source": "IMD", "updated_at": None, "detail": "No matching IMD station found for this district."}

            temp = self._float(self._pick(chosen, "Temperature", "temp", "temperature"))
            if temp is None:
                return {"available": False, "source": "IMD", "updated_at": None, "detail": "Matched IMD station did not include a current temperature."}
            payload = {
                "available": True,
                "source": "India Meteorological Department (IMD)",
                "station": str(self._pick(chosen, "Station", "Station Name", "Station_Name", "station") or district),
                "station_id": str(self._pick(chosen, "Station Id", "Station_ID", "Station_Code", "id") or station_id or ""),
                "updated_at": self._parse_imd_time(chosen),
                "temperature_c": temp,
                "humidity_pct": self._float(self._pick(chosen, "Humidity", "Relative Humidity", "humidity")),
                "rainfall_24h_mm": self._float(self._pick(chosen, "Last 24 hrs Rainfall", "Past_24_hrs_Rainfall", "rainfall")),
                "wind_kph": self._float(self._pick(chosen, "Wind Speed", "wind_speed", "windspeed")),
                "from_cache": False,
            }
            self._cache_put(key, payload)
            return payload
        except Exception as exc:
            stale = self._stale_cache(key)
            if stale:
                stale.update({"from_cache": True, "stale": True, "error": str(exc)})
                return stale
            return {"available": False, "source": "IMD", "updated_at": None, "error": str(exc), "detail": "IMD API unavailable or access not enabled."}

    def weather(self, lat: float, lon: float, district: str = "") -> dict[str, Any]:
        """Return a fused observation + forecast weather packet.

        Current temperature/humidity prefer IMD when available. Forecast rainfall,
        recent gridded rainfall signal and forecast temperature come from Open-Meteo.
        The response includes both source values so the UI can expose disagreements.
        """
        om = self._open_meteo(lat, lon, district)
        imd = self._imd_current(district)
        imd_ok = bool(imd.get("available")) and imd.get("temperature_c") is not None
        om_temp = om.get("current_temperature_c")
        imd_temp = imd.get("temperature_c") if imd_ok else None
        selected_temp = imd_temp if imd_ok else om_temp
        selected_humidity = imd.get("humidity_pct") if imd_ok and imd.get("humidity_pct") is not None else om.get("current_humidity_pct")
        selected_wind = imd.get("wind_kph") if imd_ok and imd.get("wind_kph") is not None else om.get("current_wind_kph")
        variance = abs(float(imd_temp) - float(om_temp)) if imd_temp is not None and om_temp is not None else None
        confidence = "HIGH" if imd_ok and (variance is None or variance <= 2.0) else "MEDIUM" if selected_temp is not None else "LOW"
        source = "IMD observation" if imd_ok else "Open-Meteo current estimate"
        updated_at = imd.get("updated_at") if imd_ok else om.get("updated_at")
        offline = selected_temp is None and om.get("offline")

        return {
            "district": district,
            "source": source,
            "observation_source": source,
            "updated_at": updated_at,
            "current_temperature_c": selected_temp,
            "current_humidity_pct": selected_humidity,
            "current_precipitation_mm": om.get("current_precipitation_mm"),
            "current_wind_kph": selected_wind,
            "past_7d_rain_mm": om.get("past_7d_rain_mm"),
            "forecast_rain_mm": om.get("forecast_rain_mm"),
            "forecast_days": om.get("forecast_days"),
            "forecast_temp_mean_c": om.get("forecast_temp_mean_c"),
            "max_rain_probability_pct": om.get("max_rain_probability_pct"),
            "temperature_variance_c": round(variance, 2) if variance is not None else None,
            "confidence": confidence,
            "imd": imd,
            "open_meteo": om,
            "offline": bool(offline),
            "stale": bool((imd.get("stale") if imd_ok else om.get("stale"))),
        }

    def reservoir(self, district: str) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        source = None
        remote = os.getenv("CWC_RESERVOIR_JSON_URL", "").strip()
        if remote:
            try:
                r = requests.get(remote, timeout=self.timeout)
                r.raise_for_status()
                body = r.json()
                records = body.get("records", body) if isinstance(body, dict) else body
                source = "Configured CWC reservoir feed"
            except Exception:
                records = []
        if not records and CWC_CSV.exists():
            try:
                import pandas as pd
                records = pd.read_csv(CWC_CSV).to_dict("records")
                source = "CWC reservoir snapshot CSV"
            except Exception:
                records = []
        for rec in records or []:
            if str(rec.get("district", "")).strip().lower() == district.strip().lower():
                return {"available": True, "source": source or "CWC reservoir feed", "reservoir_pct": float(rec["reservoir_pct"]), "updated_at": str(rec.get("updated_at", "")) or None, "reservoir_name": rec.get("reservoir_name")}
        return {"available": False, "source": "CWC Reservoir Monitoring adapter", "updated_at": None, "detail": "No district reservoir feed configured; using model-estimated storage."}

    def source_health(self, weather: dict[str, Any], reservoir: dict[str, Any]) -> list[dict[str, Any]]:
        now = self.now_ist()

        def age(ts: str | None) -> float | None:
            if not ts:
                return None
            try:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=IST)
                return round((now - dt.astimezone(IST)).total_seconds() / 60, 1)
            except Exception:
                return None

        imd = weather.get("imd", {})
        om = weather.get("open_meteo", {})
        imd_status = "LIVE" if imd.get("available") and not imd.get("stale") else "STALE" if imd.get("available") else "UNAVAILABLE"
        om_status = "LIVE" if om.get("updated_at") and not om.get("stale") else "STALE" if om.get("updated_at") else "OFFLINE"
        r_status = "UPDATED" if reservoir.get("available") else "ESTIMATED"
        return [
            asdict(SourceState("IMD current observation", imd_status, imd.get("updated_at"), age(imd.get("updated_at")), imd.get("station") or imd.get("detail", "Official observation layer."))),
            asdict(SourceState("Open-Meteo forecast", om_status, om.get("updated_at"), age(om.get("updated_at")), "Short-range rainfall/temperature forecast and fallback current estimate.")),
            asdict(SourceState("Reservoir storage", r_status, reservoir.get("updated_at"), age(reservoir.get("updated_at")), reservoir.get("source", ""))),
            asdict(SourceState("Groundwater", "PERIODIC", None, None, "Model baseline; connect CGWB periodic feed for production.")),
            asdict(SourceState("Population / agriculture", "REFERENCE", None, None, "Historical/reference features used by demand model.")),
        ]


live_data = LiveDataClient()
