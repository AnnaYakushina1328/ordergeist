import numpy as np


class ReviewBudget:
    """Следит за количеством ручных проверок."""

    def __init__(self, limit):
        if limit < 0:
            raise ValueError("Лимит не может быть отрицательным")

        self.limit = int(limit)
        self.used = 0
        self.overflow = 0

    @property
    def remaining(self):
        return self.limit - self.used

    def decide(self, probability, threshold):
        """Принимает решение по одному заказу."""

        if not np.isfinite(probability):
            raise ValueError("Некорректная вероятность")

        if not 0 <= probability <= 1:
            raise ValueError("Вероятность вне диапазона")

        if probability < threshold:
            return False, "below_threshold"

        if self.remaining == 0:
            self.overflow += 1
            return False, "budget_exhausted"

        self.used += 1

        return True, "manual_review"


def apply_policy(probabilities, threshold, limit):
    """Последовательно обрабатывает поток прогнозов."""

    budget = ReviewBudget(limit)

    decisions = []
    reasons = []

    for probability in probabilities:
        review, reason = budget.decide(
            probability,
            threshold,
        )

        decisions.append(review)
        reasons.append(reason)

    return (
        np.asarray(decisions, dtype=bool),
        reasons,
        budget,
    )
