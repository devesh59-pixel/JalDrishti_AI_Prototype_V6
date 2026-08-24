from app.services import models

def test_model_only_forecast_is_currently_anchored():
    p = models.forecast('Mathura', 2, use_live=False)
    assert len(p) == 2
    assert p[0]['data_mode'] == 'MODEL_FALLBACK'
    assert 0 <= p[0]['risk_score'] <= 100

def test_live_snapshot_schema():
    # Network availability is not required; the adapter must fail gracefully.
    snap = models.live_snapshot('Mathura')
    assert 'weather' in snap and 'reservoir' in snap and 'health' in snap
    assert len(snap['health']) >= 2
