import hashlib

from datetime import datetime, timezone
from threading import RLock


class RolloutController:
    """Управляет постепенным выпуском модели."""

    def __init__(
        self,
        stable="v1",
        candidate="v2",
        salt="ordergeist-2026",
    ):
        self.stable = stable
        self.candidate = candidate
        self.salt = salt

        self.mode = "stable"
        self.share = 0.0
        self.history = []
        self.lock = RLock()

    def bucket(self, user_id):
        value = f"{self.salt}:{user_id}"

        digest = hashlib.sha256(
            value.encode("utf-8")
        ).digest()

        return int.from_bytes(
            digest[:8], "big"
        ) / 2**64

    def route(self, user_id):
        with self.lock:
            if self.mode == "canary":
                if self.bucket(user_id) < self.share:
                    return self.candidate

            return self.stable

    def plan(self, user_id):
        with self.lock:
            return (
                self.route(user_id),
                self.candidate
                if self.mode == "shadow"
                else None,
            )

    def _switch(self, mode, share, reason):
        with self.lock:
            previous = self.mode

            self.mode = mode
            self.share = share

            event = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "from": previous,
                "to": mode,
                "candidate_share": share,
                "reason": reason,
            }

            self.history.append(event)

            return event

    def start_shadow(self):
        with self.lock:
            if self.mode != "stable":
                raise RuntimeError(
                    "Теневой режим начинается со stable"
                )

            return self._switch(
                "shadow", 0.0,
                "Начат теневой выпуск",
            )

    def start_canary(self, share=0.1):
        with self.lock:
            if self.mode not in {"shadow", "canary"}:
                raise RuntimeError(
                    "Сначала нужен теневой выпуск"
                )

            if not 0 < share < 1:
                raise ValueError(
                    "Некорректная доля кандидата"
                )

            return self._switch(
                "canary", share,
                "Начат канареечный выпуск",
            )

    def rollback(self, reason):
        return self._switch(
            "rollback", 0.0, reason
        )

    def status(self):
        with self.lock:
            return {
                "mode": self.mode,
                "stable": self.stable,
                "candidate": self.candidate,
                "candidate_share": self.share,
                "history": list(self.history),
            }
