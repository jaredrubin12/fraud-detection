from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

RISK_LABEL_ORDER = ["low", "medium", "high"]

# Fields that score_transaction() reads.
SCORING_FIELDS = [
    "device_risk_score",
    "is_international",
    "amount_usd",
    "velocity_24h",
    "failed_logins_24h",
    "prior_chargebacks",
]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


def find_missing_scoring_inputs(model_frame: pd.DataFrame) -> pd.DataFrame:
    """Return transactions missing any field the risk score depends on.

    A missing value would otherwise be silently scored as "no risk".
    """
    missing = model_frame[SCORING_FIELDS].isna().any(axis=1)
    return model_frame.loc[missing, ["transaction_id", "account_id"] + SCORING_FIELDS]


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    with_outcomes = scored.merge(
        chargebacks[["transaction_id", "loss_amount_usd"]], on="transaction_id", how="left"
    )
    with_outcomes["is_chargeback"] = with_outcomes["loss_amount_usd"].notna().astype(int)
    with_outcomes["fraud_loss_usd"] = with_outcomes["loss_amount_usd"].fillna(0)

    summary = (
        with_outcomes.groupby("risk_label")
        .agg(
            transactions=("transaction_id", "count"),
            total_amount_usd=("amount_usd", "sum"),
            avg_amount_usd=("amount_usd", "mean"),
            chargebacks=("is_chargeback", "sum"),
            fraud_loss_usd=("fraud_loss_usd", "sum"),
        )
        # Always show every risk group, ordered from least to most risky.
        .reindex(RISK_LABEL_ORDER)
        .rename_axis("risk_label")
        .reset_index()
    )

    count_columns = ["transactions", "total_amount_usd", "chargebacks", "fraud_loss_usd"]
    summary[count_columns] = summary[count_columns].fillna(0)
    summary["transactions"] = summary["transactions"].astype(int)
    summary["chargebacks"] = summary["chargebacks"].astype(int)

    summary["chargeback_rate"] = (summary["chargebacks"] / summary["transactions"]).fillna(0)

    total_fraud_loss = summary["fraud_loss_usd"].sum()
    if total_fraud_loss > 0:
        summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_fraud_loss
    else:
        summary["share_of_fraud_loss"] = 0.0
    return summary


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    missing_inputs = find_missing_scoring_inputs(scored)
    if not missing_inputs.empty:
        print(
            f"\nWARNING: {len(missing_inputs)} transaction(s) are missing scoring inputs "
            "and may be under-scored. Review before relying on their risk label:\n"
        )
        print(missing_inputs.to_string(index=False))

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    print("\nRisk summary\n")
    print(summarize_results(scored, chargebacks).to_string(index=False))


if __name__ == "__main__":
    main()
