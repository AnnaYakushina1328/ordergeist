from collections import deque
from threading import RLock

from src.policy import ReviewBudget


class ReviewQueue:
    """Ограниченная очередь ручных проверок."""

    def __init__(self, monthly_limit, capacity):
        if capacity <= 0:
            raise ValueError(
                "Вместимость очереди должна быть положительной"
            )

        self.budget = ReviewBudget(monthly_limit)
        self.capacity = int(capacity)

        self.pending = deque()
        self.lock = RLock()

        self.queue_overflow = 0

    def submit(self, order_id, probability, threshold):
        """Проверяет возможность отправить заказ оператору."""

        with self.lock:
            if probability < threshold:
                return False, "below_threshold"

            if self.budget.remaining == 0:
                return self.budget.decide(
                    probability,
                    threshold,
                )

            if len(self.pending) >= self.capacity:
                self.queue_overflow += 1

                return False, "queue_full"

            review, reason = self.budget.decide(
                probability,
                threshold,
            )

            if review:
                self.pending.append(order_id)

            return review, reason

    def complete(self):
        """Имитирует завершение ручной проверки."""

        with self.lock:
            if not self.pending:
                return None

            return self.pending.popleft()

    def status(self):
        with self.lock:
            return {
                "monthly_limit": self.budget.limit,
                "used": self.budget.used,
                "remaining": self.budget.remaining,
                "budget_overflow": self.budget.overflow,
                "queue_size": len(self.pending),
                "queue_capacity": self.capacity,
                "queue_overflow": self.queue_overflow,
            }
