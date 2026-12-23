import asyncio
import time

from threading import RLock

import numpy as np
import pandas as pd

from src.predictor import Predictor
from src.schemas import PredictionResponse


class OrderEngine:
    """Основная логика проверки заказов."""

    def __init__(
        self,
        bundle,
        store,
        queue,
        event_log,
        config,
    ):
        self.bundle = bundle
        self.rollout = None
        self.registry = None
        self.version_predictors = {}
        self.shadow_events = []

        self.predictor = Predictor(
            bundle,
            cache_size=config["service"].get(
                "cache_size", 0
            ),
        )
        self.store = store
        self.queue = queue
        self.event_log = event_log
        self.live_monitor = None
        self.monitoring_errors = 0

        self.timeout = (
            config["service"]["feature_timeout_ms"]
            / 1000
        )

        self.semaphore = asyncio.Semaphore(
            config["service"]["max_concurrent_requests"]
        )

        self.completed = {}
        self.lock = RLock()

    def configure_rollout(self, registry, controller):
        from collections import deque

        stable_bundle = registry.get(controller.stable)

        if tuple(stable_bundle["features"]) != tuple(
            self.bundle["features"]
        ):
            raise ValueError("Несовместимый контракт")

        self.registry = registry
        self.rollout = controller

        self.version_predictors = {
            version: Predictor(bundle, cache_size=0)
            for version, bundle in registry.bundles.items()
        }

        self.bundle = stable_bundle
        self.predictor = self.version_predictors[
            controller.stable
        ]

        self.shadow_events = deque(maxlen=10000)

    def make_frame(self, order, snapshot):
        """Собирает признаки в формате обученной модели."""

        missing = snapshot.device_risk is None

        return pd.DataFrame([{
            "amount_rub": order.amount_rub,

            "account_age_days": (
                order.account_age_days
            ),

            "payment_method": order.payment_method,

            "orders_last_hour": (
                snapshot.orders_last_hour
            ),

            "device_risk": (
                np.nan
                if missing
                else snapshot.device_risk
            ),

            "device_missing": int(missing),
        }])

    async def predict(self, order):
        started = time.perf_counter()

        async with self.semaphore:
            return await self._predict(
                order,
                started,
            )

    async def _predict(self, order, started):
        request_data = order.model_dump()

        with self.lock:
            previous = self.completed.get(
                order.order_id
            )

            if previous is not None:
                old_request, old_response = previous

                if old_request != request_data:
                    raise ValueError(
                        "Номер заказа уже используется"
                    )

                return old_response

        active_bundle = self.bundle
        active_predictor = self.predictor
        shadow_version = None

        if self.rollout is not None:
            version, shadow_version = self.rollout.plan(
                order.user_id
            )

            active_bundle = self.registry.get(version)
            active_predictor = self.version_predictors[
                version
            ]

        monitoring_frame = None

        probability = None
        device_missing = None
        fallback = False

        review = False
        reason = "below_threshold"

        try:
            snapshot = await asyncio.wait_for(
                self.store.fetch(order.user_id),
                timeout=self.timeout,
            )

        except TimeoutError:
            fallback = True
            reason = "feature_timeout"

        except Exception:
            fallback = True
            reason = "feature_error"

        if not fallback:
            try:
                device_missing = (
                    snapshot.device_risk is None
                )

                if self.live_monitor is not None:
                    monitoring_frame = self.make_frame(
                        order, snapshot
                    )

                probability = active_predictor.predict(
                    order,
                    snapshot,
                )

                if not (
                    np.isfinite(probability)
                    and 0 <= probability <= 1
                ):
                    raise ValueError(
                        "Некорректный прогноз"
                    )

            except Exception:
                probability = None
                fallback = True
                reason = "prediction_error"

        with self.lock:
            # Повторный запрос не должен расходовать
            # бюджет ещё раз.
            previous = self.completed.get(
                order.order_id
            )

            if previous is not None:
                old_request, old_response = previous

                if old_request != request_data:
                    raise ValueError(
                        "Номер заказа уже используется"
                    )

                return old_response

            if not fallback:
                review, reason = self.queue.submit(
                    order.order_id,
                    probability,
                    active_bundle["threshold"],
                )

            status = self.queue.status()

            response = PredictionResponse(
                order_id=order.order_id,
                probability=probability,

                action=(
                    "manual_review"
                    if review else "allow"
                ),

                reason=reason,

                model_name=active_bundle["name"],
                model_version=active_bundle["version"],

                fallback=fallback,
                device_missing=device_missing,

                budget_remaining=status["remaining"],
                queue_size=status["queue_size"],

                processing_ms=(
                    time.perf_counter() - started
                ) * 1000,
            )

            self.completed[order.order_id] = (
                request_data,
                response,
            )

            self.event_log.append(
                response.model_dump(mode="json")
            )

            if self.live_monitor is not None:
                try:
                    self.live_monitor.observe(
                        monitoring_frame, response
                    )
                except Exception:
                    self.monitoring_errors += 1

            if shadow_version is not None and not fallback:
                shadow_started = time.perf_counter()

                try:
                    shadow_probability = (
                        self.version_predictors[
                            shadow_version
                        ].predict(order, snapshot)
                    )

                    if not (
                        np.isfinite(shadow_probability)
                        and 0 <= shadow_probability <= 1
                    ):
                        raise ValueError(
                            "Некорректный теневой прогноз"
                        )

                    shadow_error = False

                except Exception:
                    shadow_probability = None
                    shadow_error = True

                self.shadow_events.append({
                    "order_id": order.order_id,
                    "user_id": order.user_id,
                    "version": shadow_version,
                    "probability": shadow_probability,
                    "error": shadow_error,
                    "processing_ms": (
                        time.perf_counter() - shadow_started
                    ) * 1000,
                })

            return response
