from functools import lru_cache

import numpy as np
import pandas as pd

from src.models import predict_probability


class Predictor:
    """Предсказание с необязательным кешированием."""

    def __init__(self, bundle, cache_size=0):
        self.bundle = bundle
        self.cache_size = cache_size

        self.cached_predict = lru_cache(
            maxsize=cache_size
        )(self._predict)

    def _predict(
        self,
        amount,
        age,
        payment,
        frequency,
        risk,
    ):
        missing = risk is None

        frame = pd.DataFrame([{
            "amount_rub": amount,
            "account_age_days": age,
            "payment_method": payment,
            "orders_last_hour": frequency,
            "device_risk": np.nan if missing else risk,
            "device_missing": int(missing),
        }])

        return float(
            predict_probability(
                self.bundle,
                frame,
            )[0]
        )

    def predict(self, order, snapshot):
        key = (
            float(order.amount_rub),
            int(order.account_age_days),
            str(order.payment_method),
            int(snapshot.orders_last_hour),
            snapshot.device_risk,
        )

        if self.cache_size:
            return self.cached_predict(*key)

        return self._predict(*key)

    def clear(self):
        self.cached_predict.cache_clear()

    def replace_bundle(self, bundle):
        self.clear()
        self.bundle = bundle

    def stats(self):
        info = self.cached_predict.cache_info()

        total = info.hits + info.misses

        return {
            "enabled": self.cache_size > 0,
            "hits": info.hits,
            "misses": info.misses,
            "size": info.currsize,
            "capacity": info.maxsize,
            "hit_rate": (
                info.hits / total
                if total else 0.0
            ),
        }
