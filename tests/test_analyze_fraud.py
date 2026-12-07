import pandas as pd
import pytest

from analyze_fraud import (
    RISK_LABEL_ORDER,
    find_missing_scoring_inputs,
    load_inputs,
    score_transactions,
    summarize_results,
)
from risk_rules import score_transaction


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


@pytest.fixture(scope="module")
def scored(inputs):
    accounts, transactions, _ = inputs
    return score_transactions(transactions, accounts)


@pytest.fixture(scope="module")
def summary(scored, inputs):
    _, _, chargebacks = inputs
    return summarize_results(scored, chargebacks)


def test_summary_lists_every_risk_group_in_order(summary):
    assert summary["risk_label"].tolist() == RISK_LABEL_ORDER


def test_summary_accounts_for_every_transaction(summary, inputs):
    _, transactions, _ = inputs
    assert summary["transactions"].sum() == len(transactions)


def test_summary_fraud_loss_matches_chargeback_file(summary, inputs):
    _, _, chargebacks = inputs
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud_loss"].sum() == pytest.approx(1.0)


def test_summary_shows_empty_group_as_zero():
    scored = pd.DataFrame(
        {"transaction_id": [1, 2], "amount_usd": [10.0, 20.0], "risk_label": ["low", "high"]}
    )
    chargebacks = pd.DataFrame({"transaction_id": [2], "loss_amount_usd": [20.0]})
    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["medium", "transactions"] == 0
    assert summary.loc["medium", "fraud_loss_usd"] == 0
    assert summary.loc["medium", "chargeback_rate"] == 0
    assert summary.loc["high", "share_of_fraud_loss"] == pytest.approx(1.0)


def test_no_known_fraud_is_labelled_low(scored, inputs):
    """On the repo data, every chargeback should land in medium or high."""
    _, _, chargebacks = inputs
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    assert len(fraud) == len(chargebacks)
    assert (fraud["risk_label"] != "low").all()


def test_fraud_outcome_column_does_not_affect_score(scored):
    """The score must not peek at the outcome it is trying to predict."""
    for _, row in scored.iterrows():
        tx = row.to_dict()
        flipped = dict(tx, chargeback_within_60d=1 - tx["chargeback_within_60d"])
        assert score_transaction(flipped) == score_transaction(tx)


def test_missing_scoring_inputs_are_reported(scored):
    assert find_missing_scoring_inputs(scored).empty

    with_gap = scored.copy()
    with_gap.loc[0, "device_risk_score"] = None
    missing = find_missing_scoring_inputs(with_gap)
    assert missing["transaction_id"].tolist() == [with_gap.loc[0, "transaction_id"]]
