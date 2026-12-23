from threading import RLock


class ReleaseMonitor:
    """Контроль технического состояния кандидата."""

    def __init__(
        self,
        controller,
        guardrails,
        window_seconds=60,
    ):
        self.controller = controller
        self.guardrails = guardrails
        self.window_seconds = window_seconds

        self.current_window = None
        self.errors = []
        self.latencies = []

        self.history = []
        self.lock = RLock()

    def observe(
        self,
        timestamp,
        version,
        error,
        latency_ms,
    ):
        with self.lock:
            window = int(
                timestamp // self.window_seconds
            )

            if self.current_window is None:
                self.current_window = window

            if window < self.current_window:
                raise ValueError(
                    "Нарушен порядок наблюдений"
                )

            if window > self.current_window:
                self.close_window()

                # Пропущенные окна не должны
                # объединять последовательные нарушения.
                if window > self.current_window + 1:
                    self.guardrails.observe([], [])

                self.current_window = window

            if (
                self.controller.mode == "canary"
                and version == self.controller.candidate
            ):
                self.errors.append(bool(error))
                self.latencies.append(float(latency_ms))

    def close_window(self):
        with self.lock:
            if self.current_window is None:
                return None

            result = self.guardrails.observe(
                self.errors,
                self.latencies,
            )

            result["window"] = self.current_window
            result["mode_before"] = self.controller.mode

            if (
                result["decision"] == "rollback"
                and self.controller.mode == "canary"
            ):
                self.controller.rollback(
                    result["reason"]
                )

            result["mode_after"] = self.controller.mode

            self.history.append(result)

            self.errors.clear()
            self.latencies.clear()

            return result

    def status(self):
        with self.lock:
            return {
                "current_window": self.current_window,
                "pending_requests": len(self.errors),
                "history": list(self.history),
            }
