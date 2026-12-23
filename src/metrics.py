import numpy as np

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def expected_calibration_error(y, p, bins=10):
    """Считает среднюю ошибку калибровки."""

    y = np.asarray(y)
    p = np.asarray(p)

    groups = np.minimum(
        (p * bins).astype(int),
        bins - 1,
    )

    error = 0.0

    for group in range(bins):
        mask = groups == group

        if mask.any():
            error += (
                mask.mean()
                * abs(
                    y[mask].mean()
                    - p[mask].mean()
                )
            )

    return float(error)


def classification_metrics(y, p):
    """Оценивает качество вероятностей."""

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    both_classes = len(np.unique(y)) == 2

    return {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "fraud_rate": float(y.mean()),

        "roc_auc": (
            float(roc_auc_score(y, p))
            if both_classes else None
        ),

        "pr_auc": (
            float(average_precision_score(y, p))
            if both_classes else None
        ),

        "brier": float(
            brier_score_loss(y, p)
        ),

        "log_loss": float(
            log_loss(y, p, labels=[0, 1])
        ),

        "ece": expected_calibration_error(y, p),
    }


def business_metrics(y, review, config):
    """Переводит решения модели в деньги."""

    y = np.asarray(y, dtype=int)
    review = np.asarray(review, dtype=bool)

    cfg = config["business"]

    tp = int(((y == 1) & review).sum())
    fp = int(((y == 0) & review).sum())
    fn = int(((y == 1) & ~review).sum())
    tn = int(((y == 0) & ~review).sum())

    cost = (
        fn * cfg["false_negative_cost"]
        + fp * cfg["false_positive_cost"]
    )

    no_review_cost = (
        int(y.sum())
        * cfg["false_negative_cost"]
    )

    return {
        "rows": int(len(y)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,

        "reviews": int(review.sum()),
        "review_rate": float(review.mean()),

        "precision": (
            tp / (tp + fp)
            if tp + fp else 0.0
        ),

        "recall": (
            tp / (tp + fn)
            if tp + fn else 0.0
        ),

        "cost_rub": int(cost),

        "cost_per_order_rub": float(
            cost / len(y)
        ),

        "no_review_cost_rub": int(
            no_review_cost
        ),

        "saved_rub": int(
            no_review_cost - cost
        ),
    }


def choose_threshold(y, p, config):
    """Ищет выгодный порог в пределах бюджета проверок."""

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    review_limit = (
        config["business"]["monthly_review_limit"]
        / config["data"]["orders_per_month"]
    )

    grid_size = config["training"][
        "threshold_grid_size"
    ]

    # Проверяем пороги в верхней части распределения.
    # Именно там находятся кандидаты на ручную проверку.
    quantiles = np.linspace(
        1 - review_limit,
        1,
        grid_size,
    )

    thresholds = np.unique(
        np.concatenate([
            np.quantile(p, quantiles),
            [np.nextafter(p.max(), np.inf)],
        ])
    )

    candidates = []

    for threshold in thresholds:
        review = p >= threshold

        metrics = business_metrics(
            y,
            review,
            config,
        )

        if metrics["review_rate"] <= review_limit:
            candidates.append({
                "threshold": float(threshold),
                **metrics,
            })

    # При равной стоимости выбираем меньше проверок.
    best = min(
        candidates,
        key=lambda item: (
            item["cost_rub"],
            item["reviews"],
            -item["threshold"],
        ),
    )

    return best
