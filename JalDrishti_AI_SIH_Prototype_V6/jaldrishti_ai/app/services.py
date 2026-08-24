from .ml import WaterModels

models = WaterModels()

def recommendations(district: str, months: int = 3, use_live: bool = False, live_snapshot=None):
    base = models.forecast(district, months, use_live=use_live, live_snapshot=live_snapshot)[-1]
    options = [
        ('Reduce irrigation use by 10%', {'irrigation_reduction_pct':10}),
        ('Reduce irrigation use by 20%', {'irrigation_reduction_pct':20}),
        ('Add 2 million m³ emergency supply', {'extra_supply_m3':2_000_000}),
        ('10% irrigation reduction + 2 million m³ supply', {'irrigation_reduction_pct':10,'extra_supply_m3':2_000_000}),
    ]
    sims=[]
    for name,sc in options:
        p=models.forecast(district,months,sc,use_live=use_live,live_snapshot=live_snapshot)[-1]
        sims.append({'intervention':name,'new_deficit_pct':p['deficit_pct'],'new_risk_score':p['risk_score'],'new_risk_level':p['risk_level']})
    sims.sort(key=lambda x:(x['new_deficit_pct'],x['new_risk_score']))
    return {'baseline':base,'recommended':sims}
