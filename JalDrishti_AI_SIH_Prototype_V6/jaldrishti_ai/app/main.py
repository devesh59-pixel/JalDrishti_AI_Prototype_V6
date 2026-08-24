from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .services import models, recommendations

app = FastAPI(
    title='JalDrishti AI API',
    version='6.0.0',
    description='Uttar Pradesh water intelligence across 75 districts with IMD-first current observations, Open-Meteo forecast/fallback, state-wide baseline scanning, scenario simulation and intervention support.'
)

class Scenario(BaseModel):
    rainfall_pct_change: float = 0
    temperature_change_c: float = 0
    demand_pct_change: float = 0
    agri_area_pct_change: float = 0
    reservoir_pct_drop: float = 0
    irrigation_reduction_pct: float = Field(0, ge=0, le=100)
    extra_supply_m3: float = Field(0, ge=0)

@app.get('/health')
def health():
    return {
        'status': 'ok', 'version': '6.0.0', 'state': 'Uttar Pradesh',
        'districts': len(models.districts()), 'divisions': len(models.divisions()),
        'metrics': models.metrics,
    }

@app.get('/districts')
def districts():
    return models.districts()

@app.get('/divisions')
def divisions():
    return {'state': 'Uttar Pradesh', 'divisions': models.divisions()}

@app.get('/state/scan')
def state_scan(months: int = 3, division: str | None = None):
    if months < 1 or months > 12:
        raise HTTPException(400, 'months must be between 1 and 12')
    rows = models.state_scan(months, division)
    return {
        'state': 'Uttar Pradesh', 'horizon_months': months,
        'division': division or 'All divisions', 'district_count': len(rows),
        'scan_mode': 'model-baseline', 'districts': rows,
    }

@app.get('/live/{district}')
def live(district: str):
    try:
        return models.live_snapshot(district)
    except (ValueError, IndexError) as e:
        raise HTTPException(404, str(e))

@app.get('/weather/{district}')
def weather(district: str):
    try:
        snapshot = models.live_snapshot(district)
        return {
            'district': district,
            'weather': snapshot['weather'],
            'source_health': snapshot['health'],
            'as_of': snapshot['as_of'],
        }
    except (ValueError, IndexError) as e:
        raise HTTPException(404, str(e))

@app.get('/forecast/{district}')
def forecast(district: str, months: int = 3, use_live: bool = True):
    try:
        return {
            'district': district, 'mode': 'live-fused' if use_live else 'model-only',
            'forecast': models.forecast(district, months, use_live=use_live),
            'drivers': models.explanation(district, months, use_live=use_live),
            'live': models.live_snapshot(district) if use_live else None,
        }
    except (ValueError, IndexError) as e:
        raise HTTPException(404, str(e))

@app.post('/simulate/{district}')
def simulate(district: str, scenario: Scenario, months: int = 3, use_live: bool = True):
    try:
        return {
            'district': district, 'scenario': scenario.model_dump(),
            'forecast': models.forecast(district, months, scenario.model_dump(), use_live=use_live),
        }
    except (ValueError, IndexError) as e:
        raise HTTPException(404, str(e))

@app.get('/recommendations/{district}')
def recs(district: str, months: int = 3):
    try:
        return recommendations(district, months)
    except (ValueError, IndexError) as e:
        raise HTTPException(404, str(e))
