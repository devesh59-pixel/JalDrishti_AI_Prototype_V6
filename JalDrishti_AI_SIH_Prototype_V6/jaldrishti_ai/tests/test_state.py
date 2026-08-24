from app.services import models


def test_up_scope_has_75_districts():
    districts = models.districts()
    assert len(districts) == 75
    assert len({d['district'] for d in districts}) == 75
    assert len(models.divisions()) == 18


def test_state_scan_covers_up():
    scan = models.state_scan(3)
    assert len(scan) == 75
    assert all('risk_score' in row for row in scan)
    assert all(row.get('state') == 'Uttar Pradesh' for row in scan)
