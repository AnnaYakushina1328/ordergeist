import numpy as np


class Guardrails:
    """Следит за техническими метриками кандидата."""

    def __init__(
        self,
        min_requests=1000,
        max_error_rate=0.01,
        max_p95_ms=100,
        consecutive_bad_windows=2,
    ):
        self.min_requests = min_requests
        self.max_error_rate = max_error_rate
        self.max_p95_ms = max_p95_ms
        self.limit = consecutive_bad_windows

        self.error_streak = 0
        self.latency_streak = 0

    def observe(self, errors, latencies_ms):
        errors = np.asarray(errors, dtype=bool)
        latencies = np.asarray(
            latencies_ms, dtype=float
        )

        if len(errors) != len(latencies):
            raise ValueError(
                "Размеры массивов не совпадают"
            )

        if not np.isfinite(latencies).all():
            raise ValueError("Некорректные задержки")

        if (latencies < 0).any():
            raise ValueError("Отрицательная задержка")

        n = len(errors)

        result = {
            "requests": n,
            "errors": int(errors.sum()),
            "error_rate": (
                float(errors.mean()) if n else None
            ),
            "p95_ms": (
                float(np.percentile(latencies, 95))
                if n else None
            ),
            "decision": "continue",
            "reason": "Метрики в пределах нормы",
        }

        if n < self.min_requests:
            # Недостаточное окно не считается
            # ни успешным, ни плохим.
            self.error_streak = 0
            self.latency_streak = 0

            result["decision"] = "hold"
            result["reason"] = "Недостаточно запросов"

        else:
            error_bad = (
                result["error_rate"] > self.max_error_rate
            )

            latency_bad = (
                result["p95_ms"] > self.max_p95_ms
            )

            self.error_streak = (
                self.error_streak + 1
                if error_bad else 0
            )

            self.latency_streak = (
                self.latency_streak + 1
                if latency_bad else 0
            )

            if self.error_streak >= self.limit:
                result["decision"] = "rollback"
                result["reason"] = (
                    "Превышена доля технических ошибок"
                )

            elif self.latency_streak >= self.limit:
                result["decision"] = "rollback"
                result["reason"] = (
                    "Превышен бюджет задержки"
                )

            elif error_bad or latency_bad:
                result["decision"] = "hold"
                result["reason"] = (
                    "Обнаружено первое нарушение"
                )

        result["error_streak"] = self.error_streak
        result["latency_streak"] = self.latency_streak

        return result
