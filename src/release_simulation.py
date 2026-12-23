import json

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.registry import ModelRegistry
from src.rollout import RolloutController
from src.guardrails import Guardrails
from src.release_monitor import ReleaseMonitor
from src.review_queue import ReviewQueue
from src.models import predict_probability


OUTPUT = Path("reports/rollout")


def main():
    config = yaml.safe_load(
        Path("configs/rollout.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    simulation = config["simulation"]

    rng = np.random.default_rng(
        simulation["seed"]
    )

    registry = ModelRegistry.from_directory(
        "artifacts/generated/full"
    )

    controller = RolloutController(
        stable=config["stable_version"],
        candidate=config["candidate_version"],
        salt=config["assignment_salt"],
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
        config["window_seconds"],
    )

    queue = ReviewQueue(
        monthly_limit=3000,
        capacity=100,
    )

    data = pd.read_csv(
        "data/generated/full/replay.csv.gz"
    )

    data = data.sort_values(
        "decision_time",
        kind="stable",
    ).reset_index(drop=True)

    phases = [
        (
            "stable",
            simulation["stable_windows"],
        ),
        (
            "shadow",
            simulation["shadow_windows"],
        ),
        (
            "canary",
            simulation["healthy_canary_windows"],
        ),
        (
            "incident",
            simulation["incident_windows"],
        ),
        (
            "recovery",
            simulation["recovery_windows"],
        ),
    ]

    per_window = simulation["requests_per_window"]

    required = sum(
        count for _, count in phases
    ) * per_window

    if len(data) < required:
        raise ValueError(
            "Недостаточно заказов для симуляции"
        )

    data = data.iloc[:required].copy()

    # Настоящие прогнозы замороженных моделей.
    # Пакетное вычисление ускоряет симуляцию.
    probabilities = {}

    for version, bundle in registry.bundles.items():
        probabilities[version] = np.asarray(
            predict_probability(
                bundle,
                data[bundle["features"]],
            )
        ).reshape(-1)

        assert np.isfinite(
            probabilities[version]
        ).all()

        assert (
            (probabilities[version] >= 0)
            & (probabilities[version] <= 1)
        ).all()

    events = []
    windows = []
    switches = []

    minute = 0

    def record_switch(event):
        switches.append({
            **event,
            "virtual_minute": minute + 1,
        })

    for phase, count in phases:

        if phase == "shadow":
            record_switch(
                controller.start_shadow()
            )

        elif phase == "canary":
            record_switch(
                controller.start_canary(
                    config["canary_share"]
                )
            )

        for _ in range(count):
            minute += 1

            start = (minute - 1) * per_window
            end = start + per_window

            mode_before = controller.mode

            queue_before = queue.status()

            current_events = []

            for offset, index in enumerate(
                range(start, end)
            ):
                row = data.iloc[index]

                user_id = str(row["user_id"])
                order_id = str(row["order_id"])

                version, shadow = controller.plan(
                    user_id
                )

                bundle = registry.get(version)

                probability = float(
                    probabilities[version][index]
                )

                # Искусственная техническая авария.
                error = bool(
                    phase == "incident"
                    and version == controller.candidate
                    and rng.random() < simulation[
                        "injected_error_rate"
                    ]
                )

                # Это синтетические задержки,
                # а не результат HTTP-бенчмарка.
                latency = float(
                    rng.lognormal(
                        mean=np.log(
                            12 if version == "v1" else 16
                        ),
                        sigma=0.25,
                    )
                )

                if error:
                    probability = None
                    review = False
                    reason = "prediction_error"
                else:
                    review, reason = queue.submit(
                        order_id,
                        probability,
                        bundle["threshold"],
                    )

                # Условная производительность операторов:
                # завершение одной проверки каждые 30 заказов.
                if offset % 30 == 0:
                    queue.complete()

                shadow_probability = (
                    float(probabilities[shadow][index])
                    if shadow is not None
                    else None
                )

                timestamp = (
                    (minute - 1)
                    * config["window_seconds"]
                    + offset / per_window
                    * config["window_seconds"]
                )

                monitor.observe(
                    timestamp,
                    version,
                    error,
                    latency,
                )

                current_events.append({
                    "minute": minute,
                    "phase": phase,
                    "mode": mode_before,
                    "order_id": order_id,
                    "user_id": user_id,
                    "version": version,
                    "probability": probability,
                    "shadow_version": shadow,
                    "shadow_probability": shadow_probability,
                    "error": error,
                    "latency_ms_simulated": latency,
                    "review": review,
                    "reason": reason,
                })

            # Закрываем виртуальное окно явно.
            # Сбрасываем номер, чтобы следующий вызов
            # observe не закрыл его повторно.
            result = monitor.close_window()
            monitor.current_window = None

            queue_after = queue.status()

            if (
                mode_before != "rollback"
                and controller.mode == "rollback"
            ):
                switches.append({
                    **controller.history[-1],
                    "virtual_minute": minute,
                })

                # Само переключение не изменяет очередь.
                assert queue.status() == queue_after

            frame = pd.DataFrame(current_events)

            candidate = frame[
                frame["version"] == controller.candidate
            ]

            windows.append({
                "minute": minute,
                "phase": phase,
                "mode_before": mode_before,
                "mode_after": controller.mode,
                "requests": len(frame),
                "candidate_requests": len(candidate),
                "candidate_share": (
                    len(candidate) / len(frame)
                ),
                "shadow_requests": int(
                    frame["shadow_version"].notna().sum()
                ),
                "errors": int(frame["error"].sum()),
                "error_rate": float(
                    frame["error"].mean()
                ),
                "candidate_error_rate": (
                    float(candidate["error"].mean())
                    if len(candidate) else None
                ),
                "p95_ms_simulated": float(
                    frame[
                        "latency_ms_simulated"
                    ].quantile(0.95)
                ),
                "candidate_p95_ms_simulated": (
                    result["p95_ms"]
                ),
                "guardrail_decision": result["decision"],
                "guardrail_reason": result["reason"],
                "error_streak": result["error_streak"],
                "budget_before": queue_before["remaining"],
                "budget_after": queue_after["remaining"],
                "queue_size": queue_after["queue_size"],
            })

            events.extend(current_events)

            print(
                f"Минута {minute:02d} | "
                f"{phase:10} | "
                f"v2={len(candidate):4d} | "
                f"ошибок={frame['error'].sum():4d} | "
                f"{result['decision']:8} | "
                f"режим={controller.mode}"
            )

    events = pd.DataFrame(events)
    windows = pd.DataFrame(windows)

    recovery = events[
        events["phase"] == "recovery"
    ]

    shadow_events = events[
        events["phase"] == "shadow"
    ]

    rollback_windows = windows[
        windows["guardrail_decision"] == "rollback"
    ]

    canary = events[
        events["phase"].isin([
            "canary", "incident"
        ])
        & events["mode"].eq("canary")
    ]

    assignments = canary.groupby(
        "user_id"
    )["version"].nunique()

    report = {
        "requests": len(events),
        "windows": len(windows),
        "final_mode": controller.mode,
        "rollback_minute": (
            int(rollback_windows.iloc[0]["minute"])
            if len(rollback_windows)
            else None
        ),
        "shadow_predictions": int(
            shadow_events[
                "shadow_probability"
            ].notna().sum()
        ),
        "shadow_served_by_stable": bool(
            shadow_events["version"].eq("v1").all()
        ),
        "stable_user_assignment": bool(
            assignments.le(1).all()
        ),
        "recovery_requests": len(recovery),
        "recovery_errors": int(
            recovery["error"].sum()
        ),
        "recovery_all_stable": bool(
            recovery["version"].eq("v1").all()
        ),
        "recovery_error_rate": float(
            recovery["error"].mean()
        ),
        "queue": queue.status(),
        "latencies_are_simulated": True,
        "errors_are_injected": True,
        "predictions_are_real": True,
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    events.to_csv(
        OUTPUT / "events.csv.gz",
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0,
        },
    )

    windows.to_csv(
        OUTPUT / "windows.csv",
        index=False,
    )

    (OUTPUT / "switches.json").write_text(
        json.dumps(
            switches,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (OUTPUT / "summary.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    assert report["final_mode"] == "rollback"
    assert report["rollback_minute"] == 10
    assert report["recovery_all_stable"]
    assert report["recovery_errors"] == 0
    assert report["shadow_served_by_stable"]
    assert report["stable_user_assignment"]
    assert report["queue"]["used"] <= 3000


if __name__ == "__main__":
    main()
