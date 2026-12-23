from collections import deque
from threading import RLock

import pandas as pd

from src.monitor import MonitoringSystem
from src.features import FEATURE_COLUMNS


class LiveMonitoring:
    """Ограниченный буфер наблюдений работающего сервиса."""

    def __init__(self, reference, capacity=10000):
        self.monitor = MonitoringSystem(reference)
        self.capacity = capacity
        self.records = deque(maxlen=capacity)
        self.total = 0
        self.lock = RLock()

    def observe(self, frame, response):
        features = None

        if frame is not None:
            features = frame.iloc[0].to_dict()

        record = {
            "features": features,
            "event": {
                "error": response.fallback,
                "fallback": response.fallback,
                "device_missing": response.device_missing,
                "processing_ms": response.processing_ms,
            },
        }

        with self.lock:
            self.records.append(record)
            self.total += 1

    def status(self, queue_status):
        with self.lock:
            records = list(self.records)
            total = self.total

        features = [
            record["features"]
            for record in records
            if record["features"] is not None
        ]

        events = [
            record["event"]
            for record in records
        ]

        frame = pd.DataFrame(
            features,
            columns=FEATURE_COLUMNS,
        )

        budget = {
            "processed_orders": total,
            "used": queue_status["used"],
            "queue_size": queue_status["queue_size"],
            "queue_capacity": queue_status["queue_capacity"],
        }

        result = self.monitor.evaluate(
            frame,
            events=events,
            budget=budget if total else None,
            window_id="rolling",
        )

        result.update({
            "total_observed": total,
            "buffer_size": len(records),
            "buffer_capacity": self.capacity,
            "feature_rows": len(features),
            "latency_scope": "engine_processing",
        })

        return result
