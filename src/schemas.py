from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OrderRequest(BaseModel):
    """Данные заказа, доступные в момент оформления."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    order_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)

    amount_rub: float = Field(gt=0)
    account_age_days: int = Field(ge=0)
    payment_method: str = Field(min_length=1, max_length=100)


class FeatureSnapshot(BaseModel):
    """Состояние признаков на момент решения."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    orders_last_hour: int = Field(ge=0)
    device_risk: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class PredictionResponse(BaseModel):
    """Результат проверки заказа."""

    order_id: str

    probability: float | None

    action: Literal[
        "allow",
        "manual_review",
    ]

    reason: str

    model_name: str
    model_version: str

    fallback: bool
    device_missing: bool | None

    budget_remaining: int
    queue_size: int

    processing_ms: float

    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
