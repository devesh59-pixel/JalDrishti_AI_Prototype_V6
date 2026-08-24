from app.services import models

def test_forecast_shape():
    out=models.forecast('Mathura',3)
    assert len(out)==3
    assert all('deficit_pct' in r for r in out)

def test_intervention_not_worse_for_demand():
    base=models.forecast('Mathura',3)[-1]['demand_m3']
    reduced=models.forecast('Mathura',3,{'irrigation_reduction_pct':20})[-1]['demand_m3']
    assert reduced <= base
