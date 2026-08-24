from app.live_data import LiveDataClient


def test_imd_temperature_has_priority(monkeypatch):
    client = LiveDataClient()
    monkeypatch.setattr(client, "_imd_current", lambda d: {
        "available": True, "temperature_c": 31.0, "humidity_pct": 70,
        "wind_kph": 5, "updated_at": client.now_ist().isoformat(), "station": "Test IMD"
    })
    monkeypatch.setattr(client, "_open_meteo", lambda lat, lon, d: {
        "current_temperature_c": 28.0, "current_humidity_pct": 75,
        "current_wind_kph": 7, "forecast_rain_mm": 30, "forecast_days": 7,
        "forecast_temp_mean_c": 29, "past_7d_rain_mm": 12, "updated_at": client.now_ist().isoformat()
    })
    w = client.weather(27.0, 78.0, "Test")
    assert w["current_temperature_c"] == 31.0
    assert w["observation_source"] == "IMD observation"
    assert w["temperature_variance_c"] == 3.0


def test_open_meteo_fallback(monkeypatch):
    client = LiveDataClient()
    monkeypatch.setattr(client, "_imd_current", lambda d: {"available": False})
    monkeypatch.setattr(client, "_open_meteo", lambda lat, lon, d: {
        "current_temperature_c": 29.5, "current_humidity_pct": 72,
        "current_wind_kph": 6, "forecast_rain_mm": 20, "forecast_days": 7,
        "forecast_temp_mean_c": 30, "past_7d_rain_mm": 8, "updated_at": client.now_ist().isoformat()
    })
    w = client.weather(27.0, 78.0, "Test")
    assert w["current_temperature_c"] == 29.5
    assert w["observation_source"] == "Open-Meteo current estimate"
