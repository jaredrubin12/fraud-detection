from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


import pytest


def make_tx(**overrides):
    """A low-risk baseline transaction that scores 0; override one field at a time."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


def test_baseline_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


# Each signal: (field, values from least to most risky, expected points added at each value).
SIGNAL_POINTS = [
    ("device_risk_score", [39, 40, 69, 70, 100], [0, 10, 10, 25, 25]),
    ("is_international", [0, 1], [0, 15]),
    ("amount_usd", [499.99, 500, 999.99, 1000], [0, 10, 10, 25]),
    ("velocity_24h", [2, 3, 5, 6, 10], [0, 5, 5, 20, 20]),
    ("failed_logins_24h", [1, 2, 4, 5], [0, 10, 10, 20]),
    ("prior_chargebacks", [0, 1, 2, 3], [0, 5, 20, 20]),
]


@pytest.mark.parametrize("field, values, expected_points", SIGNAL_POINTS)
def test_signal_points_at_each_threshold(field, values, expected_points):
    for value, points in zip(values, expected_points):
        assert score_transaction(make_tx(**{field: value})) == points, f"{field}={value}"


@pytest.mark.parametrize("field, values, _", SIGNAL_POINTS)
def test_riskier_value_never_lowers_score(field, values, _):
    """Guards against any rule pointing the wrong way (the original defect)."""
    scores = [score_transaction(make_tx(**{field: value})) for value in values]
    assert scores == sorted(scores), f"{field} scores went down as risk went up: {scores}"


@pytest.mark.parametrize(
    "field, risky_value",
    [
        ("device_risk_score", 85),
        ("is_international", 1),
        ("velocity_24h", 8),
        ("prior_chargebacks", 2),
    ],
)
def test_previously_reversed_signals_add_risk(field, risky_value):
    assert score_transaction(make_tx(**{field: risky_value})) > 0


def test_score_is_capped_at_100():
    worst = make_tx(
        device_risk_score=95,
        is_international=1,
        amount_usd=5000,
        velocity_24h=12,
        failed_logins_24h=9,
        prior_chargebacks=4,
    )
    assert score_transaction(worst) == 100


def test_transaction_with_every_warning_sign_is_high_risk():
    """Mirrors transaction 50011, which the original logic scored 0 / low."""
    tx = make_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_small_purchase_with_takeover_signals_is_high_risk():
    """Fraud is not only large purchases: mirrors transaction 50014 ($49.99)."""
    tx = make_tx(
        device_risk_score=72,
        is_international=1,
        amount_usd=49.99,
        velocity_24h=9,
        failed_logins_24h=7,
        prior_chargebacks=3,
    )
    assert label_risk(score_transaction(tx)) == "high"


@pytest.mark.parametrize(
    "score, label",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
)
def test_label_risk_boundaries(score, label):
    assert label_risk(score) == label
