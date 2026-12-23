def budget_status(
    processed_orders,
    used,
    monthly_limit=3000,
    expected_monthly_orders=200000,
    queue_size=0,
    queue_capacity=100,
    warning=0.80,
    critical=0.95,
    queue_warning=0.90,
):
    """Оценка расходования бюджета и состояния очереди."""

    if (
        processed_orders < 0
        or monthly_limit <= 0
        or expected_monthly_orders <= 0
        or queue_capacity <= 0
        or not 0 <= used <= monthly_limit
        or used > processed_orders
        or not 0 <= queue_size <= queue_capacity
    ):
        raise ValueError("Некорректные показатели бюджета")

    remaining = monthly_limit - used

    utilization = used / monthly_limit

    order_progress = (
        processed_orders / expected_monthly_orders
    )

    review_rate = (
        used / processed_orders
        if processed_orders else 0.0
    )

    allowed_rate = (
        monthly_limit / expected_monthly_orders
    )

    if remaining == 0:
        orders_until_exhaustion = 0
        exhaustion_order = None

    elif review_rate > 0:
        orders_until_exhaustion = (
            remaining / review_rate
        )

        exhaustion_order = (
            processed_orders
            + orders_until_exhaustion
        )

    else:
        orders_until_exhaustion = None
        exhaustion_order = None

    early_exhaustion = bool(
        remaining == 0
        and processed_orders < expected_monthly_orders
    )

    projected_early_exhaustion = bool(
        exhaustion_order is not None
        and exhaustion_order < expected_monthly_orders
    )

    queue_utilization = (
        queue_size / queue_capacity
    )

    if utilization >= critical:
        status = "critical"
    elif (
        utilization >= warning
        or projected_early_exhaustion
        or queue_utilization >= queue_warning
    ):
        status = "warning"
    else:
        status = "stable"

    return {
        "processed_orders": processed_orders,
        "used": used,
        "remaining": remaining,
        "utilization": utilization,
        "order_progress": order_progress,
        "review_rate": review_rate,
        "allowed_review_rate": allowed_rate,
        "orders_until_exhaustion": orders_until_exhaustion,
        "projected_exhaustion_order": exhaustion_order,
        "early_exhaustion": early_exhaustion,
        "projected_early_exhaustion": projected_early_exhaustion,
        "queue_utilization": queue_utilization,
        "status": status,
    }
