from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from .live_data import live_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'district_monthly.csv'
MODEL_DIR = ROOT / 'models'
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = ['population','agri_area_ha','rainfall_mm','temperature_c','reservoir_pct','groundwater_depth_m','month','year']

@dataclass
class Metrics:
    mae: float
    r2: float

class WaterModels:
    def __init__(self):
        self.demand_model = None
        self.avail_model = None
        self.metrics = {}
        self.df = self._load()
        self._fit_or_load()

    def _load(self):
        df = pd.read_csv(DATA, parse_dates=['date'])
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        return df.sort_values(['district','date']).reset_index(drop=True)

    def _fit_or_load(self):
        dp = MODEL_DIR/'demand_model.joblib'; ap = MODEL_DIR/'availability_model.joblib'; mp = MODEL_DIR/'metrics.joblib'
        signature = f"{len(self.df)}:{self.df['district'].nunique()}:{self.df['date'].max().date()}"
        if dp.exists() and ap.exists() and mp.exists():
            loaded_metrics = joblib.load(mp)
            if loaded_metrics.get('_dataset_signature') == signature:
                self.demand_model = joblib.load(dp); self.avail_model = joblib.load(ap); self.metrics = loaded_metrics; return
        cutoff = self.df['date'].quantile(0.8)
        train, test = self.df[self.df.date <= cutoff], self.df[self.df.date > cutoff]
        Xtr, Xte = train[FEATURES], test[FEATURES]
        self.demand_model = RandomForestRegressor(n_estimators=140, random_state=42, min_samples_leaf=3, max_depth=18, n_jobs=-1)
        self.avail_model = RandomForestRegressor(n_estimators=140, random_state=7, min_samples_leaf=3, max_depth=18, n_jobs=-1)
        self.demand_model.fit(Xtr, train['water_demand_m3']); self.avail_model.fit(Xtr, train['available_water_m3'])
        d = self.demand_model.predict(Xte); a = self.avail_model.predict(Xte)
        self.metrics = {'demand': Metrics(mean_absolute_error(test.water_demand_m3,d), r2_score(test.water_demand_m3,d)).__dict__, 'availability': Metrics(mean_absolute_error(test.available_water_m3,a), r2_score(test.available_water_m3,a)).__dict__, '_dataset_signature': signature}
        joblib.dump(self.demand_model, dp); joblib.dump(self.avail_model, ap); joblib.dump(self.metrics, mp)

    def districts(self):
        latest = self.df.sort_values('date').groupby('district').tail(1)
        cols = [c for c in ['state','division','district','lat','lon'] if c in latest.columns]
        return latest[cols].sort_values('district').to_dict('records')

    def divisions(self):
        if 'division' not in self.df.columns:
            return []
        return sorted(self.df['division'].dropna().unique().tolist())

    def state_scan(self, months=3, division=None):
        """Vectorized state-wide baseline scan.

        Only the requested horizon month is needed for the command-center ranking,
        so all districts are transformed first and both random-forest models are
        called in batches. This avoids hundreds of tiny DataFrame/predict calls and
        keeps the 75-district state view responsive. Live API calls remain disabled
        here; selected-district live fusion is handled separately.
        """
        meta = pd.DataFrame(self.districts())
        if division and division != 'All divisions' and 'division' in meta.columns:
            meta = meta[meta['division'] == division]
        base = pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).normalize().replace(day=1)
        dt = base + pd.DateOffset(months=months)
        records = meta.to_dict('records')
        feature_rows = [self._future_row(rec['district'], dt, {}, {}, months) for rec in records]
        X = pd.DataFrame(feature_rows)[FEATURES]
        demand_vals = self.demand_model.predict(X)
        avail_vals = self.avail_model.predict(X)
        rows = []
        for rec, feat, demand, avail in zip(records, feature_rows, demand_vals, avail_vals):
            demand = float(demand); avail = float(avail)
            deficit = max(0.0, demand-avail)
            deficit_pct = 100.0*deficit/max(demand,1.0)
            score, level = self.risk(deficit_pct, feat['reservoir_pct'], feat['groundwater_depth_m'])
            rows.append({**rec, 'risk_score': score, 'risk_level': level, 'deficit_pct': round(deficit_pct,1), 'demand_m3': round(demand,0), 'availability_m3': round(avail,0)})
        return sorted(rows, key=lambda x: x['risk_score'], reverse=True)

    def district_meta(self, district):
        row = self.df[self.df.district == district].iloc[-1]
        return {'state': row.get('state', 'Uttar Pradesh'), 'division': row.get('division', ''), 'district': district, 'lat': float(row.lat), 'lon': float(row.lon)}

    def live_snapshot(self, district):
        meta = self.district_meta(district)
        weather = live_data.weather(meta['lat'], meta['lon'], district)
        reservoir = live_data.reservoir(district)
        return {'district': district, 'weather': weather, 'reservoir': reservoir, 'health': live_data.source_health(weather, reservoir), 'as_of': live_data.now_ist().isoformat()}

    def _future_row(self, district, dt, scenario, live=None, step=1):
        hist = self.df[self.df.district == district]
        last = hist.iloc[-1]
        years = max((dt - last.date).days/365.25, 0)
        same_month = hist[hist.date.dt.month == dt.month].tail(7)
        seasonal_rain = float(same_month.rainfall_mm.mean()) if len(same_month) else float(hist.rainfall_mm.tail(12).mean())
        seasonal_temp = float(same_month.temperature_c.mean()) if len(same_month) else float(last.temperature_c)

        rain, temp = seasonal_rain, seasonal_temp
        res = float(last.reservoir_pct)
        live_weather = (live or {}).get('weather', {})
        live_res = (live or {}).get('reservoir', {})
        if step == 1 and live_weather and live_weather.get('forecast_rain_mm') is not None:
            days = max(float(live_weather.get('forecast_days', 16)), 1)
            monthly_projection = float(live_weather['forecast_rain_mm']) * (30.44 / days)
            rain = 0.72 * monthly_projection + 0.28 * seasonal_rain
            if live_weather.get('forecast_temp_mean_c') is not None:
                temp = 0.8 * float(live_weather['forecast_temp_mean_c']) + 0.2 * seasonal_temp
        elif live_weather and live_weather.get('forecast_rain_mm') is not None:
            # Let the newest short-range signal gently influence later seasonal months.
            days = max(float(live_weather.get('forecast_days', 16)), 1)
            projected = float(live_weather['forecast_rain_mm']) * (30.44 / days)
            weight = max(0.08, 0.30 / step)
            rain = (1-weight)*seasonal_rain + weight*projected

        if live_res.get('available'):
            res = float(live_res['reservoir_pct'])
        else:
            # Physically-inspired reservoir estimate: recent wetness nudges storage; monthly depletion follows.
            wetness = 0.0
            if live_weather.get('past_7d_rain_mm') is not None:
                wetness = min(8.0, float(live_weather['past_7d_rain_mm']) * 0.05)
            res = min(100.0, float(last.reservoir_pct) + wetness)
        res = max(5.0, res - 1.5*(step-1) - scenario.get('reservoir_pct_drop',0))

        gw = float(last.groundwater_depth_m) + 0.08*max(years*12,1)
        rain *= (1 + scenario.get('rainfall_pct_change',0)/100)
        temp += scenario.get('temperature_change_c',0)
        pop = float(last.population) * (1.013 ** years)
        agri = float(last.agri_area_ha) * (1 + scenario.get('agri_area_pct_change',0)/100)
        return {'population':pop,'agri_area_ha':agri,'rainfall_mm':max(0,rain),'temperature_c':temp,'reservoir_pct':res,'groundwater_depth_m':gw,'month':dt.month,'year':dt.year}

    @staticmethod
    def risk(deficit_pct, reservoir_pct, groundwater_depth_m):
        score = 1.45*max(deficit_pct,0) + 0.35*max(0,70-reservoir_pct) + 1.1*max(0,groundwater_depth_m-12)
        score = float(np.clip(score,0,100))
        if score < 20: level='Safe'
        elif score < 40: level='Watch'
        elif score < 60: level='Moderate'
        elif score < 80: level='High'
        else: level='Critical'
        return round(score,1), level

    def forecast(self, district, months=3, scenario=None, use_live=True, live_snapshot=None):
        scenario = scenario or {}
        if district not in set(self.df.district): raise ValueError('Unknown district')
        live = (live_snapshot if live_snapshot is not None else self.live_snapshot(district)) if use_live else {}
        base = pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None).normalize().replace(day=1)
        out=[]
        for step in range(1,months+1):
            dt = base + pd.DateOffset(months=step)
            row = self._future_row(district, dt, scenario, live, step)
            X = pd.DataFrame([row])[FEATURES]
            demand = float(self.demand_model.predict(X)[0]) * (1 + scenario.get('demand_pct_change',0)/100)
            avail = float(self.avail_model.predict(X)[0])
            demand *= (1 - scenario.get('irrigation_reduction_pct',0)/100 * 0.55)
            avail += scenario.get('extra_supply_m3',0)
            deficit = max(0, demand-avail); deficit_pct = 100*deficit/max(demand,1)
            score, level = self.risk(deficit_pct,row['reservoir_pct'],row['groundwater_depth_m'])
            out.append({'date':dt.date().isoformat(),'demand_m3':round(demand,0),'availability_m3':round(avail,0),'deficit_m3':round(deficit,0),'deficit_pct':round(deficit_pct,1),'risk_score':score,'risk_level':level,'features':{k:round(float(v),2) for k,v in row.items()},'data_mode':'LIVE_FUSED' if use_live and not live.get('weather',{}).get('offline') else 'MODEL_FALLBACK'})
        return out

    def explanation(self, district, horizon=3, use_live=True, live_snapshot=None, prediction=None):
        pred = prediction or self.forecast(district,horizon,use_live=use_live,live_snapshot=live_snapshot)[-1]; f = pred['features']
        drivers = {'Low rainfall': max(0, 100-f['rainfall_mm']) * 0.30,'Low reservoir storage': max(0, 70-f['reservoir_pct']) * 0.75,'Groundwater stress': max(0, f['groundwater_depth_m']-10) * 2.1,'High temperature': max(0, f['temperature_c']-28) * 1.6,'Agricultural demand pressure': max(0, f['agri_area_ha']/10000) * 0.7}
        total=sum(drivers.values()) or 1
        return sorted([{'factor':k,'contribution_pct':round(v/total*100,1)} for k,v in drivers.items()], key=lambda x:x['contribution_pct'], reverse=True)
