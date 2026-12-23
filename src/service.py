import json
import os

from contextlib import asynccontextmanager

import joblib

from fastapi import FastAPI, HTTPException, Request

from src.common import ROOT, load_config, file_hash
from src.schemas import OrderRequest, PredictionResponse

from src.engine import OrderEngine
from src.feature_store import LocalFeatureStore
from src.review_queue import ReviewQueue
from src.event_log import EventLog


def load_bundle():
    """Загружает проверенный артефакт модели."""

    directory = (
        ROOT / "artifacts" / "generated" / "full"
    )

    path = directory / "selected.joblib"

    manifest = json.loads(
        (directory / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    if file_hash(path) != manifest["selected_sha256"]:
        raise RuntimeError(
            "Контрольная сумма модели не совпадает"
        )

    return joblib.load(path)


def create_engine():
    config = load_config()

    config["service"]["cache_size"] = int(
        os.getenv("ORDERGEIST_CACHE_SIZE", "0")
    )

    store = LocalFeatureStore()

    # Несколько демонстрационных пользователей.
    store.put("demo-low", {
        "orders_last_hour": 0,
        "device_risk": 0.1,
    })

    store.put("demo-medium", {
        "orders_last_hour": 1,
        "device_risk": 0.5,
    })

    store.put("demo-high", {
        "orders_last_hour": 5,
        "device_risk": 0.95,
    })

    queue = ReviewQueue(
        monthly_limit=config["business"][
            "monthly_review_limit"
        ],

        capacity=config["service"][
            "queue_capacity"
        ],
    )

    return OrderEngine(
        bundle=load_bundle(),
        store=store,
        queue=queue,

        event_log=EventLog(
            ROOT / "reports" / "monitoring" / "service.log"
        ),

        config=config,
    )


def create_app(engine=None):

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = (
            engine
            if engine is not None
            else create_engine()
        )

        if os.getenv("ORDERGEIST_MONITORING", "0") == "1":
            import pandas as pd

            from src.live_monitoring import LiveMonitoring

            reference = pd.read_csv(
                ROOT / "data/generated/full/train.csv.gz"
            )

            app.state.engine.live_monitor = LiveMonitoring(
                reference
            )

        yield

    app = FastAPI(
        title="Ordergeist",
        description=(
            "Локальный сервис оценки риска "
            "мошеннических заказов"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request):
        engine = request.app.state.engine

        return {
            "status": "ok",
            "model": engine.bundle["name"],
            "model_version": engine.bundle["version"],
        }

    @app.get("/ready")
    async def ready(request: Request):
        engine = request.app.state.engine

        import asyncio

        try:
            await asyncio.wait_for(
                engine.store.fetch("__healthcheck__"),
                timeout=engine.timeout,
            )

        except Exception:
            raise HTTPException(
                status_code=503,
                detail="Источник признаков недоступен",
            )

        return {"status": "ready"}

    @app.get("/model")
    def model_info(request: Request):
        bundle = request.app.state.engine.bundle

        return {
            "name": bundle["name"],
            "version": bundle["version"],
            "threshold": bundle["threshold"],
            "features": bundle["features"],
        }

    @app.post(
        "/predict",
        response_model=PredictionResponse,
    )
    async def predict(
        order: OrderRequest,
        request: Request,
    ):
        try:
            return await request.app.state.engine.predict(
                order
            )

        except ValueError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            )

    @app.get("/metrics")
    def metrics(request: Request):
        engine = request.app.state.engine

        return {
            "service": engine.event_log.summary(),
            "queue": engine.queue.status(),
            "cache": engine.predictor.stats(),
        }

    @app.get("/monitoring/status")
    def monitoring_status(request: Request):
        engine = request.app.state.engine

        if engine.live_monitor is None:
            return {
                "enabled": False,
                "reason": "Мониторинг отключён",
            }

        result = engine.live_monitor.status(
            engine.queue.status()
        )

        result["enabled"] = True
        result["monitoring_errors"] = (
            engine.monitoring_errors
        )

        return result

    @app.post("/reviews/complete")
    def complete_review(request: Request):
        order_id = (
            request.app.state.engine.queue.complete()
        )

        return {
            "completed": order_id is not None,
            "order_id": order_id,
        }

    return app


app = create_app()
