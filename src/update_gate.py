import math


def decide_update(quality, technical, incumbent="v1", candidate="v3"):
    """Принимает решение без автоматической замены модели."""

    checks = {
        **quality,
        **technical,
    }

    if not checks:
        raise ValueError("Отсутствуют результаты проверок")

    failed = [
        name for name, passed in checks.items()
        if passed is False
    ]

    pending = [
        name for name, passed in checks.items()
        if passed is not True and passed is not False
    ]

    if failed:
        status = "rejected"
    elif pending:
        status = "pending"
    else:
        status = "approved_for_shadow"

    return {
        "status": status,
        "active_version": incumbent,
        "candidate_version": candidate,
        "failed_checks": failed,
        "pending_checks": pending,
        "checks": checks,
        "automatic_promotion": False,
        "shadow_allowed": status == "approved_for_shadow",
    }


def technical_gates(
    p95_ms,
    error_rate,
    successful_rps,
    target_rps,
    compatible,
    tests_passed,
    gates,
):
    """Проверяет результаты технического эксперимента."""

    return {
        "latency": bool(
            math.isfinite(p95_ms)
            and 0 <= p95_ms <= gates["max_p95_ms"]
        ),
        "error_rate": bool(
            math.isfinite(error_rate)
            and 0 <= error_rate <= gates["max_error_rate"]
        ),
        "throughput": bool(
            target_rps > 0
            and math.isfinite(successful_rps)
            and successful_rps >= target_rps * 0.95
        ),
        "feature_compatibility": compatible is True,
        "automated_tests": tests_passed is True,
    }