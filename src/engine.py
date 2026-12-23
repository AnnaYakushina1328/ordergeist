import asyncio
import time

from threading import RLock

import numpy as np
import pandas as pd

from src.models import predict_probability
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
        self.store = store
        self.queue = queue
        self.event_log = event_log

        self.timeout = (
            config["service"]["feature_timeout_ms"]
            / 1000
        )

        self.semaphore = asyncio.Semaphore(
            config["service"]["max_concurrent_requests"]
        )

        self.completed = {}
        self.lock = RLock()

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
                frame = self.make_frame(
                    order,
                    snapshot,
                )

                device_missing = bool(
                    frame.iloc[0]["device_missing"]
                )

                probability = float(
                    predict_probability(
                        self.bundle,
                        frame,
                    )[0]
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
                    self.bundle["threshold"],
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

                model_name=self.bundle["name"],
                model_version=self.bundle["version"],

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

            return response
