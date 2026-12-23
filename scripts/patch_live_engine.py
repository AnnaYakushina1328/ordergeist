from pathlib import Path


path = Path("src/engine.py")
source = path.read_text(encoding="utf-8-sig")

changes = [
    (
        "        self.event_log = event_log",
        """        self.event_log = event_log
        self.live_monitor = None
        self.monitoring_errors = 0"""
    ),
    (
        "        probability = None\n        device_missing = None",
        """        monitoring_frame = None

        probability = None
        device_missing = None"""
    ),
    (
        """                probability = active_predictor.predict(""",
        """                if self.live_monitor is not None:
                    monitoring_frame = self.make_frame(
                        order, snapshot
                    )

                probability = active_predictor.predict("""
    ),
    (
        """            if shadow_version is not None and not fallback:""",
        """            if self.live_monitor is not None:
                try:
                    self.live_monitor.observe(
                        monitoring_frame, response
                    )
                except Exception:
                    self.monitoring_errors += 1

            if shadow_version is not None and not fallback:"""
    ),
]

for old, new in changes:
    if source.count(old) != 1:
        raise RuntimeError(
            f"Не найден уникальный участок: {old}"
        )

    source = source.replace(old, new, 1)

compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print("OrderEngine: мониторинг подключён")
