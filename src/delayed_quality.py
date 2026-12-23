import numpy as np
import pandas as pd

from src.metrics import (
    classification_metrics,
    business_metrics,
)


def available_labels(predictions, labels, as_of):
    """Присоединяет только доступные на момент оценки метки."""

    cutoff = pd.to_datetime(as_of, utc=True)

    predictions = predictions.drop(
        columns=["is_fraud", "label_ready_time"],
        errors="ignore",
    ).copy()

    predictions["decision_time"] = pd.to_datetime(
        predictions["decision_time"],
        utc=True,
    )

    predictions = predictions.loc[
        predictions["decision_time"] <= cutoff
    ].copy()

    labels = labels[
        ["order_id", "label_ready_time", "is_fraud"]
    ].copy()

    labels["label_ready_time"] = pd.to_datetime(
        labels["label_ready_time"],
        utc=True,
    )

    labels = labels.loc[
        labels["label_ready_time"] <= cutoff
    ]

    result = predictions.merge(
        labels,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    result["label_available"] = (
        result["is_fraud"].notna()
    )

    return result


def cohort_metrics(
    predictions,
    labels,
    as_of,
    config,
    frequency="D",
    min_samples=1000,
    min_positives=30,
    min_ready_fraction=0.95,
):
    """Оценивает исторические решения по когортам."""

    data = available_labels(
        predictions,
        labels,
        as_of,
    )

    data["cohort"] = (
        data["decision_time"].dt.floor(frequency)
    )

    rows = []

    for (cohort, version), group in data.groupby(
        ["cohort", "model_version"]
    ):
        ready = group.loc[
            group["label_available"]
        ].copy()

        total = len(group)
        mature = len(ready)

        ready_fraction = mature / total

        positives = int(
            ready["is_fraud"].sum()
        )

        row = {
            "cohort": cohort.isoformat(),
            "model_version": version,
            "as_of": pd.to_datetime(
                as_of, utc=True
            ).isoformat(),
            "total_orders": total,
            "mature_orders": mature,
            "immature_orders": total - mature,
            "ready_fraction": ready_fraction,
            "positives": positives,
        }

        if mature == 0:
            row["status"] = "waiting_labels"

        else:
            y = ready["is_fraud"].to_numpy(dtype=int)

            review = ready["review"].to_numpy(dtype=bool)

            row.update(
                business_metrics(y, review, config)
            )

            probabilities = pd.to_numeric(
                ready["probability"],
                errors="coerce",
            ).to_numpy(dtype=float)

            valid = (
                np.isfinite(probabilities)
                & (probabilities >= 0)
                & (probabilities <= 1)
            )

            row["scored_orders"] = int(valid.sum())
            row["score_coverage"] = float(valid.mean())

            if valid.any():
                quality = classification_metrics(
                    y[valid],
                    probabilities[valid],
                )

                for name in (
                    "roc_auc",
                    "pr_auc",
                    "brier",
                    "log_loss",
                    "ece",
                ):
                    row[name] = quality[name]

            if ready_fraction < min_ready_fraction:
                row["status"] = "partial_labels"

            elif (
                mature < min_samples
                or positives < min_positives
                or int(y[valid].sum()) < min_positives
                or not (y[valid] == 0).any()
            ):
                row["status"] = "insufficient_data"

            else:
                row["status"] = "ready"

        rows.append(row)

    return pd.DataFrame(rows)
