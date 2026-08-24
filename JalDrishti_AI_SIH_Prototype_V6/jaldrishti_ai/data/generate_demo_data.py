from pathlib import Path
import zlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'district_monthly.csv'
CATALOG = HERE / 'up_district_catalog.csv'

catalog = pd.read_csv(CATALOG)
months = pd.date_range('2018-01-01', '2026-07-01', freq='MS')
rows = []

# Division-level multipliers only shape the synthetic demonstration baseline.
# They are NOT claims about official district water stress.
division_stress = {
    'Agra': .82, 'Aligarh': .86, 'Prayagraj': .91, 'Ayodhya': .94,
    'Moradabad': .98, 'Kanpur': .90, 'Azamgarh': 1.01, 'Meerut': .88,
    'Devipatan': 1.05, 'Chitrakoot': .80, 'Lucknow': .96, 'Bareilly': 1.04,
    'Basti': 1.04, 'Varanasi': .97, 'Gorakhpur': 1.07, 'Jhansi': .76,
    'Mirzapur': .79, 'Saharanpur': .92,
}

for idx, rec in catalog.iterrows():
    district = rec['district']
    division = rec['division']
    lat, lon = float(rec['lat']), float(rec['lon'])
    seed = zlib.crc32(district.encode('utf-8')) & 0xffffffff
    rng = np.random.default_rng(seed)

    # Synthetic ranges are deliberately heterogeneous so the state view contains
    # meaningful variation for ranking, scenario testing and visual demos.
    pop0 = rng.uniform(1.15e6, 5.8e6)
    agri0 = rng.uniform(48_000, 190_000)
    district_jitter = rng.uniform(.88, 1.12)
    stress_factor = division_stress.get(division, .95) * district_jitter
    reservoir = rng.uniform(38, 82)
    groundwater = rng.uniform(7, 21)

    # Eastern UP gets a slightly wetter synthetic seasonal baseline than western/
    # Bundelkhand-like longitudes. This is only a plausible training surface.
    east_wetness = np.clip((lon - 77.2) / 6.7, 0, 1)
    latitude_heat = np.clip((28.8 - lat) / 5.0, -0.2, 1.0)

    for i, dt in enumerate(months):
        m = dt.month
        pop = pop0 * (1.013 ** (i / 12))
        monsoon_wave = max(0, 210 * np.sin((m - 5) / 12 * np.pi * 2) + 76)
        seasonal_rain = monsoon_wave * (0.84 + 0.28 * east_wetness)
        rainfall = max(0, seasonal_rain + rng.normal(0, 38))
        temp = 24.5 + 9.5*np.sin((m-3)/12*np.pi*2) + 1.3*latitude_heat + rng.normal(0,1.35)
        agri = agri0 * (1 + rng.normal(0, .055))
        crop_factor = 1.28 if m in [4,5,6,10,11] else .91
        irrigation = agri * crop_factor * (1.42 if rainfall < 60 else .92)
        domestic = pop * (.112 + .013*np.sin((m-3)/12*np.pi*2))
        industrial = (.095 + .05 * rng.random()) * domestic * (1 + .009*i/12)
        demand = domestic + industrial + irrigation
        inflow = rainfall * (5000 + 900*east_wetness) + rng.normal(0,110000)
        evaporation = max(0, temp-18) * 25500
        release = demand * rng.uniform(.42,.59)
        reservoir = np.clip(reservoir + inflow/2.9e7 - evaporation/2.9e7 - release/2.9e7, 10, 98)
        groundwater += (.03 if rainfall > 125 else -.04) + rng.normal(0,.018)
        groundwater = np.clip(groundwater, 4, 32)
        storage_m3 = reservoir/100 * rng.uniform(52e6, 78e6)
        groundwater_supply = max(0, (34-groundwater))*5600
        available = (storage_m3*.0072 + groundwater_supply + rainfall*1550) * stress_factor

        rows.append({
            'date': dt.date().isoformat(), 'state': 'Uttar Pradesh', 'division': division,
            'district': district, 'lat': lat, 'lon': lon,
            'population': round(pop), 'agri_area_ha': round(agri),
            'rainfall_mm': round(rainfall,2), 'temperature_c': round(temp,2),
            'reservoir_pct': round(reservoir,2), 'groundwater_depth_m': round(groundwater,2),
            'domestic_demand_m3': round(domestic,2), 'industrial_demand_m3': round(industrial,2),
            'irrigation_demand_m3': round(irrigation,2), 'water_demand_m3': round(demand,2),
            'available_water_m3': round(available,2)
        })

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f'Wrote {OUT} with {len(out):,} rows across {out.district.nunique()} districts and {out.division.nunique()} divisions')
