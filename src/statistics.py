import numpy as np


def order_costs(y, review, config):
    """Считает стоимость решения по каждому заказу."""

    y = np.asarray(y, dtype=int)
    review = np.asarray(review, dtype=bool)

    cfg = config["business"]

    return (
        cfg["false_negative_cost"]
        * ((y == 1) & ~review)
        + cfg["false_positive_cost"]
        * ((y == 0) & review)
    )


def paired_user_bootstrap(
    users,
    baseline_costs,
    model_costs,
    iterations=1000,
    confidence=0.95,
    seed=2026,
):
    """Оценивает экономию с учётом повторных заказов."""

    users = np.asarray(users)
    baseline_costs = np.asarray(
        baseline_costs,
        dtype=float,
    )
    model_costs = np.asarray(
        model_costs,
        dtype=float,
    )

    if not (
        len(users)
        == len(baseline_costs)
        == len(model_costs)
    ):
        raise ValueError("Размеры массивов не совпадают")

    if len(users) == 0:
        raise ValueError("Пустая выборка")

    if iterations < 2:
        raise ValueError("Слишком мало повторов")

    if not 0 < confidence < 1:
        raise ValueError("Некорректный уровень доверия")

    unique_users, inverse = np.unique(
        users,
        return_inverse=True,
    )

    n_users = len(unique_users)

    savings = baseline_costs - model_costs

    # Сначала собираем статистику по пользователям.
    group_savings = np.bincount(
        inverse,
        weights=savings,
    )

    group_counts = np.bincount(inverse)

    rng = np.random.default_rng(seed)

    estimates = np.empty(iterations)

    for i in range(iterations):
        selected = rng.integers(
            0,
            n_users,
            size=n_users,
        )

        estimates[i] = (
            group_savings[selected].sum()
            / group_counts[selected].sum()
        )

    alpha = 1 - confidence

    low, high = np.quantile(
        estimates,
        [alpha / 2, 1 - alpha / 2],
    )

    return {
        "users": int(n_users),
        "orders": int(len(users)),
        "iterations": int(iterations),
        "confidence": float(confidence),
        "seed": int(seed),
        "mean_saving_per_order": float(savings.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "positive_effect_confirmed": bool(low > 0),
    }
