 # JalDrishti AI V6 — Uttar Pradesh Water Intelligence

JalDrishti AI V6 is a state-scale SIH prototype for forecasting water demand, water availability and district water-stress risk across all 75 Uttar Pradesh districts.

## V6 architecture

- **Dual custom ML models:** RandomForestRegressor for future water demand and future water availability.
- **IMD-first current observation:** V6 tries the official IMD current-weather API for the selected district/station.
- **Open-Meteo forecast/fallback:** short-range rainfall/temperature forecast and fallback current estimate.
- **Weather consensus:** both source values are preserved; temperature variance and confidence are shown in the dashboard.
- **CWC-compatible reservoir adapter:** consume a configured JSON feed or `data/cwc_reservoir_live.csv`; otherwise storage is explicitly marked estimated.
- **75-district state scan:** vectorized model inference for a fast UP command-center ranking.
- **Scenario + intervention engine:** rainfall, temperature, agriculture, reservoir, irrigation and emergency-supply what-if simulations.
- **FastAPI + Streamlit:** API backend with animated glass portfolio frontend.

## Important data boundary

The bundled historical district dataset is **synthetic demonstration/training data**. Live/near-live weather can be fused for the selected district. Production use requires validated official historical and operational pipelines for IMD, CWC, CGWB, agriculture and population data.

## Install (CMD)

```cmd
cd /d "PATH_TO\jaldrishti_ai"
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

V6 pins `scikit-learn==1.8.0` to match the packaged Random Forest model serialization version.

## Run backend

```cmd
python -m uvicorn app.main:app --reload --port 8000
```

API docs: `http://127.0.0.1:8000/docs`

## Run dashboard

Open a second CMD:

```cmd
cd /d "PATH_TO\jaldrishti_ai"
.venv\Scripts\activate.bat
streamlit run frontend\dashboard.py
```

Dashboard: `http://localhost:8501`

## IMD current-weather integration

V6 uses the official IMD endpoint documented as:

`https://api.imd.gov.in/api/v1/current_wx`

IMD API access may be subject to its terms/IP-whitelisting. The adapter therefore fails gracefully to Open-Meteo rather than breaking the dashboard.

For districts where automatic station-name matching is insufficient, copy:

`data/imd_station_map.example.csv` → `data/imd_station_map.csv`

and enter an official station id.

## Main API routes

- `GET /health`
- `GET /districts`
- `GET /divisions`
- `GET /state/scan?months=3`
- `GET /live/{district}`
- `GET /weather/{district}`
- `GET /forecast/{district}?months=3&use_live=true`
- `POST /simulate/{district}?months=3`
- `GET /recommendations/{district}?months=3`

## Inspect the trained models

```cmd
python inspect_models.py
```

This prints each Random Forest, tree count, feature importances and saved validation metrics.
