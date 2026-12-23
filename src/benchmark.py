import argparse
import asyncio
import json
import os
import platform
import random
import subprocess
import sys
import time

from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import psutil

from src.common import ROOT


BASE_URL = "http://127.0.0.1:8765"
OUTPUT = ROOT / "reports" / "benchmark"

THREADS = 1
SEED = 2026


def make_payloads(count, workload, seed=SEED):
    rng = random.Random(seed)

    users = [
        "demo-low",
        "demo-medium",
        "demo-high",
        "unknown-user",
    ]

    templates = []

    for _ in range(64):
        templates.append({
            "user_id": rng.choice(users),
            "amount_rub": rng.randint(100, 50000),
            "account_age_days": rng.randint(0, 1000),
            "payment_method": rng.choice([
                "card", "sbp", "cash",
            ]),
        })

    result = []

    for i in range(count):
        if workload == "repeated":
            row = dict(rng.choice(templates))

        else:
            row = {
                "user_id": rng.choice(users),
                "amount_rub": round(
                    rng.uniform(100, 50000), 6
                ),
                "account_age_days": rng.randint(
                    0, 1000
                ),
                "payment_method": rng.choice([
                    "card", "sbp", "cash",
                ]),
            }

        row["order_id"] = f"{workload}-{seed}-{i}"

        result.append(row)

    return result


def start_server(cache_size):
    env = os.environ.copy()

    env.update({
        "ORDERGEIST_CACHE_SIZE": str(cache_size),
        "OMP_NUM_THREADS": str(THREADS),
        "MKL_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": str(THREADS),
        "NUMEXPR_NUM_THREADS": str(THREADS),
    })

    process = subprocess.Popen(
        [
            sys.executable,
            "-m", "uvicorn",
            "src.service:app",
            "--host", "127.0.0.1",
            "--port", "8765",
            "--no-access-log",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError(
                    "Сервер завершился при запуске"
                )

            try:
                response = httpx.get(
                    BASE_URL + "/ready",
                    timeout=1,
                )

                if response.status_code == 200:
                    return process

            except httpx.HTTPError:
                pass

            time.sleep(0.25)

        raise RuntimeError(
            "Сервер не успел запуститься"
        )

    except Exception:
        stop_server(process)
        raise


def stop_server(process):
    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=10)

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


async def run_load(
    payloads,
    rps,
    concurrency=64,
):
    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency,
    )

    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        limits=limits,
        timeout=10,
    ) as client:

        start = time.perf_counter()

        async def send(index, payload):
            planned = start + index / rps

            delay = planned - time.perf_counter()

            if delay > 0:
                await asyncio.sleep(delay)

            async with semaphore:
                dispatched = time.perf_counter()

                try:
                    response = await client.post(
                        "/predict",
                        json=payload,
                    )

                    finished = time.perf_counter()

                    body = (
                        response.json()
                        if response.status_code == 200
                        else {}
                    )

                    return {
                        "order_id": payload["order_id"],
                        "status": response.status_code,
                        "http_ms": (
                            finished - dispatched
                        ) * 1000,
                        "scheduled_ms": (
                            finished - planned
                        ) * 1000,
                        "processing_ms": body.get(
                            "processing_ms"
                        ),
                        "probability": body.get(
                            "probability"
                        ),
                        "action": body.get("action"),
                        "reason": body.get("reason"),
                        "fallback": body.get(
                            "fallback", False
                        ),
                    }

                except httpx.HTTPError:
                    finished = time.perf_counter()

                    return {
                        "order_id": payload["order_id"],
                        "status": 0,
                        "http_ms": (
                            finished - dispatched
                        ) * 1000,
                        "scheduled_ms": (
                            finished - planned
                        ) * 1000,
                        "fallback": True,
                    }

        rows = await asyncio.gather(*[
            send(i, payload)
            for i, payload in enumerate(payloads)
        ])

        elapsed = time.perf_counter() - start

    return pd.DataFrame(rows), elapsed


def memory_mb(process):
    return (
        psutil.Process(process.pid)
        .memory_info().rss / 1024**2
    )


def run_case(
    cache_size,
    workload,
    rps,
    duration,
    repeat,
):
    process = start_server(cache_size)

    try:
        # Прогрев не включаем в итоговые замеры.
        warmup = make_payloads(
            200, workload,
            SEED + 1 if workload == "unique" else SEED
        )

        asyncio.run(
            run_load(warmup, 100)
        )

        before = httpx.get(
            BASE_URL + "/metrics"
        ).json()

        rss_before = memory_mb(process)

        payloads = make_payloads(
            rps * duration,
            workload,
            SEED,
        )

        # Признаки те же, но номера заказов новые.
        for row in payloads:
            row["order_id"] = (
                "measured-" + row["order_id"]
            )

        frame, elapsed = asyncio.run(
            run_load(payloads, rps)
        )

        rss_after = memory_mb(process)

        after = httpx.get(
            BASE_URL + "/metrics"
        ).json()

        hits = (
            after["cache"]["hits"]
            - before["cache"]["hits"]
        )

        misses = (
            after["cache"]["misses"]
            - before["cache"]["misses"]
        )

        successful = (
            frame["status"].eq(200)
            & ~frame["fallback"].fillna(False)
        )

        summary = {
            "mode": (
                "optimized"
                if cache_size else "baseline"
            ),
            "cache_size": cache_size,
            "workload": workload,
            "target_rps": rps,
            "repeat": repeat,
            "requests": len(frame),
            "elapsed_seconds": elapsed,
            "actual_rps": len(frame) / elapsed,
            "successful_rps": (
                successful.sum() / elapsed
            ),
            "error_rate": float(
                1 - successful.mean()
            ),
            "median_http_ms": float(
                frame["http_ms"].median()
            ),
            "p95_http_ms": float(
                frame["http_ms"].quantile(0.95)
            ),
            "p99_http_ms": float(
                frame["http_ms"].quantile(0.99)
            ),
            "p95_scheduled_ms": float(
                frame["scheduled_ms"].quantile(0.95)
            ),
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_hit_rate": (
                hits / (hits + misses)
                if hits + misses else 0.0
            ),
        }

        summary["passed"] = bool(
            summary["p95_http_ms"] <= 100
            and summary["p95_scheduled_ms"] <= 100
            and summary["error_rate"] <= 0.01
            and summary["successful_rps"] >= rps * 0.95
        )

        for key in [
            "mode", "workload",
            "target_rps", "repeat",
        ]:
            frame[key] = summary[key]

        print(
            f'{summary["mode"]:10} '
            f'{workload:10} '
            f'{rps:3} RPS | '
            f'p95={summary["p95_http_ms"]:7.2f} мс | '
            f'факт={summary["actual_rps"]:7.2f} RPS | '
            f'кеш={summary["cache_hit_rate"]:.1%} | '
            f'{"OK" if summary["passed"] else "FAIL"}'
        )

        return summary, frame

    finally:
        stop_server(process)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rates = (
        [10, 50]
        if args.quick
        else [10, 50, 100, 200]
    )

    duration = 3 if args.quick else 10
    repeats = 1 if args.quick else 3

    summaries = []
    measurements = []

    for workload in [
        "repeated", "unique"
    ]:
        for rps in rates:
            for repeat in range(repeats):

                # Чередуем порядок режимов.
                modes = (
                    [0, 4096]
                    if repeat % 2 == 0
                    else [4096, 0]
                )

                for cache_size in modes:
                    summary, frame = run_case(
                        cache_size,
                        workload,
                        rps,
                        duration,
                        repeat,
                    )

                    summaries.append(summary)
                    measurements.append(frame)

    suffix = "quick" if args.quick else "full"

    pd.DataFrame(summaries).to_csv(
        OUTPUT / f"summary_{suffix}.csv",
        index=False,
    )

    pd.concat(
        measurements,
        ignore_index=True,
    ).to_csv(
        OUTPUT / f"raw_{suffix}.csv.gz",
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0,
        },
    )

    metadata = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "physical_cores": psutil.cpu_count(
            logical=False
        ),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": (
            psutil.virtual_memory().total / 1024**3
        ),
        "threads": THREADS,
        "duration_seconds": duration,
        "repeats": repeats,
        "rates": rates,
        "seed": SEED,
        "artifact_size_mb": (
            (
                ROOT / "artifacts" / "generated"
                / "full" / "selected.joblib"
            ).stat().st_size / 1024**2
        ),
    }

    (OUTPUT / f"environment_{suffix}.json").write_text(
        json.dumps(
            metadata,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nРезультаты сохранены:", OUTPUT)


if __name__ == "__main__":
    main()
