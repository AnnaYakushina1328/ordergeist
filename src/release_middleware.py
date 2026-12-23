import json
import time

from pathlib import Path

import yaml

from fastapi.responses import Response

from src.guardrails import Guardrails
from src.release_monitor import ReleaseMonitor


def attach_release_monitor(app, controller):
    config = yaml.safe_load(
        Path("configs/rollout.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    guardrails = Guardrails(
        min_requests=config["min_window_requests"],
        max_error_rate=config["max_error_rate"],
        max_p95_ms=config["max_p95_ms"],
        consecutive_bad_windows=config[
            "consecutive_bad_windows"
        ],
    )

    monitor = ReleaseMonitor(
        controller,
        guardrails,
        window_seconds=config["window_seconds"],
    )

    @app.middleware("http")
    async def monitor_predictions(request, call_next):
        if request.url.path != "/predict":
            return await call_next(request)

        started = time.perf_counter()

        payload = await request.body()

        try:
            order = json.loads(payload)

            planned_version = controller.route(
                order.get("user_id", "")
            )

        except (ValueError, AttributeError):
            planned_version = controller.stable

        try:
            response = await call_next(request)

            body = b"".join([
                chunk
                async for chunk in response.body_iterator
            ])

        except Exception:
            monitor.observe(
                time.time(),
                planned_version,
                True,
                (time.perf_counter() - started) * 1000,
            )

            raise

        try:
            result = json.loads(body)
        except ValueError:
            result = {}

        if not isinstance(result, dict):
            result = {}

        latency = (
            time.perf_counter() - started
        ) * 1000

        # Ошибки валидации запроса не являются
        # техническими ошибками модели.
        if (
            response.status_code == 200
            or response.status_code >= 500
        ):
            monitor.observe(
                time.time(),
                result.get(
                    "model_version",
                    planned_version,
                ),
                (
                    response.status_code >= 500
                    or result.get("fallback", False)
                ),
                latency,
            )

        return Response(
            content=body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
            background=response.background,
        )

    @app.get("/rollout/guardrails")
    def guardrails_status():
        return monitor.status()

    return monitor
