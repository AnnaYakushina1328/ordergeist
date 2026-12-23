from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data_contract import validate_features
from src.drift import DriftMonitor
from src.budget_monitor import budget_status


def load_monitoring_config():
    return yaml.safe_load(
        Path("configs/monitoring.yaml").read_text(
            encoding="utf-8-sig"
        )
    )


def technical_metrics(events):
    if not events:
        return {
            "requests": 0,
            "error_rate": None,
            "fallback_rate": None,
            "missing_device_rate": None,
            "p95_ms": None,
        }

    latencies = [
        float(event["processing_ms"])
        for event in events
        if event.get("processing_ms") is not None
    ]

    total = len(events)

    return {
        "requests": total,
        "error_rate": sum(
            bool(event.get("error"))
            for event in events
        ) / total,
        "fallback_rate": sum(
            bool(event.get("fallback"))
            for event in events
        ) / total,
        "missing_device_rate": sum(
            bool(event.get("device_missing"))
            for event in events
        ) / total,
        "p95_ms": (
            float(np.percentile(latencies, 95))
            if latencies else None
        ),
    }


class MonitoringSystem:
    """Объединяет независимые направления мониторинга."""

    def __init__(self, reference, config=None):
        self.config = (
            config or load_monitoring_config()
        )

        self.categories = sorted(
            reference["payment_method"]
            .dropna()
            .unique()
            .tolist()
        )

        cfg = self.config["drift"]

        self.drift = DriftMonitor(
            bins=cfg["bins"],
            min_samples=cfg["min_samples"],
            warning=cfg["psi_warning"],
            critical=cfg["psi_critical"],
            epsilon=cfg["epsilon"],
        ).fit(reference)

    def evaluate(
        self,
        frame,
        events=None,
        budget=None,
        window_id=None,
    ):
        signals = []

        def signal(code, severity, action, **details):
            signals.append({
                "code": code,
                "severity": severity,
                "action": action,
                **details,
            })

        contract = validate_features(
            frame,
            self.categories,
        )

        cfg = self.config["contract"]

        contract_error = (
            contract["schema_error"]
            or contract["invalid_rate"]
            > cfg["max_invalid_rate"]
        )

        if contract_error:
            signal(
                "CONTRACT_ERROR",
                "critical",
                "Проверить источник и изолировать ошибки данных",
                invalid_rate=contract["invalid_rate"],
            )

        unknown = contract["unknown_category_rate"]

        if (
            unknown is not None
            and unknown > cfg["max_unknown_category_rate"]
        ):
            signal(
                "UNKNOWN_CATEGORY",
                "warning",
                "Проверить появление новых категорий",
                unknown_rate=unknown,
            )

        # Даже небольшое загрязнение окна не считаем дрейфом.
        if (
            contract["schema_error"]
            or contract["invalid_rows"] > 0
        ):
            drift = pd.DataFrame()

            drift_status = "blocked_by_contract"

        else:
            drift = self.drift.compare(frame)

            drift_status = "evaluated"

            for item in drift.to_dict("records"):
                if item["status"] == "critical":
                    signal(
                        "DATA_DRIFT",
                        "warning",
                        "Исследовать распределение и дождаться меток",
                        feature=item["feature"],
                        psi=item["psi"],
                    )

                elif item["status"] == "warning":
                    signal(
                        "DRIFT_WARNING",
                        "warning",
                        "Продолжить наблюдение",
                        feature=item["feature"],
                        psi=item["psi"],
                    )

        technical = technical_metrics(events or [])

        cfg = self.config["technical"]

        if technical["requests"] >= cfg["min_requests"]:
            if technical["error_rate"] > cfg["max_error_rate"]:
                signal(
                    "TECHNICAL_ERROR",
                    "critical",
                    "Диагностировать технические ошибки",
                )

            if (
                technical["p95_ms"] is not None
                and technical["p95_ms"] > cfg["max_p95_ms"]
            ):
                signal(
                    "LATENCY_ERROR",
                    "critical",
                    "Проверить нагрузку и зависимости",
                )

            if (
                technical["fallback_rate"]
                > cfg["max_fallback_rate"]
            ):
                signal(
                    "FALLBACK_HIGH",
                    "critical",
                    "Проверить модель и хранилище признаков",
                )

        budget_result = None

        if budget is not None:
            cfg = self.config["budget"]

            budget_result = budget_status(
                **budget,
                monthly_limit=cfg["monthly_limit"],
                expected_monthly_orders=(
                    cfg["expected_monthly_orders"]
                ),
                warning=cfg["warning_utilization"],
                critical=cfg["critical_utilization"],
                queue_warning=cfg["max_queue_utilization"],
            )

            if budget_result["status"] != "stable":
                signal(
                    "BUDGET_RISK",
                    budget_result["status"],
                    "Пересмотреть интенсивность ручных проверок",
                )

        return {
            "window_id": window_id,
            "contract": contract,
            "technical": technical,
            "drift_status": drift_status,
            "drift": drift.to_dict("records"),
            "budget": budget_result,
            "signals": signals,
            "automatic_retraining": False,
        }
