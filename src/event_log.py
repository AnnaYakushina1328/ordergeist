import json

from collections import Counter
from threading import RLock

import numpy as np


class EventLog:
    """Журнал решений и технических событий."""

    def __init__(self, path=None):
        self.path = path
        self.lock = RLock()

        self.events = []
        self.counters = Counter()

        if self.path is not None:
            self.path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

    def append(self, event):
        with self.lock:
            self.events.append(event)

            self.counters["requests"] += 1

            self.counters[
                event["reason"]
            ] += 1

            if event.get("fallback"):
                self.counters["fallbacks"] += 1

            if event.get("device_missing"):
                self.counters["missing_device"] += 1

            if self.path is not None:
                with self.path.open(
                    "a",
                    encoding="utf-8",
                ) as file:
                    file.write(
                        json.dumps(
                            event,
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )

    def summary(self):
        with self.lock:
            latencies = [
                event["processing_ms"]
                for event in self.events
            ]

            total = len(self.events)

            return {
                "requests": total,

                "fallback_rate": (
                    self.counters["fallbacks"] / total
                    if total else 0.0
                ),

                "missing_device_rate": (
                    self.counters["missing_device"] / total
                    if total else 0.0
                ),

                "median_ms": (
                    float(np.median(latencies))
                    if total else 0.0
                ),

                "p95_ms": (
                    float(np.percentile(latencies, 95))
                    if total else 0.0
                ),

                "counters": dict(self.counters),
            }
