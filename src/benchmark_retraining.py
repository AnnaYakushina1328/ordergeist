import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import time

import httpx
import pandas as pd
import psutil

from src import benchmark
from src.common import ROOT, file_hash, save_json


OUTPUT = ROOT / "reports/retraining"
RATES = [50, 100, 200]
DURATION = 10
REPEATS = 3
SEED = 2026


def start_server(version):
    # Не используем порт уже работающего сервиса.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    benchmark.BASE_URL = f"http://127.0.0.1:{port}"

    env = os.environ.copy()

    env.update({
        "ORDERGEIST_TEST_VERSION": version,
        "ORDERGEIST_CACHE_SIZE": "0",
        "ORDERGEIST_MONITORING": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    process = subprocess.Popen(
        [
            sys.executable,
            "-m", "uvicorn",
            "src.retraining_service:app",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--no-access-log",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
    )

    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Тестовый сервер завершился")

            try:
                response = httpx.get(
                    benchmark.BASE_URL + "/ready",
                    timeout=1,
                )

                if response.status_code == 200:
                    info = httpx.get(
                        benchmark.BASE_URL + "/model",
                        timeout=5,
                    ).json()

                    if info["version"] != version:
                        raise RuntimeError(
                            "Запущена неправильная модель"
                        )

                    return process

            except httpx.HTTPError:
                pass

            time.sleep(0.25)

        raise RuntimeError("Сервер не успел запуститься")

    except Exception:
        benchmark.stop_server(process)
        raise


def make_payloads(count, seed, prefix):
    rows = benchmark.make_payloads(
        count, "unique", seed
    )

    for row in rows:
        row["order_id"] = prefix + row["order_id"]

    return rows


def run_case(version, rps, repeat):
    process = start_server(version)

    try:
        warmup = make_payloads(
            200, SEED + 1, "warmup-"
        )

        warmup_frame, _ = asyncio.run(
            benchmark.run_load(warmup, 100)
        )

        warmup_ok = (
            warmup_frame["status"].eq(200)
            & ~warmup_frame["fallback"].fillna(False)
        )

        if not warmup_ok.all():
            raise RuntimeError("Ошибки при прогреве")

        rss_before = benchmark.memory_mb(process)

        payloads = make_payloads(
            rps * DURATION,
            SEED,
            "measured-",
        )

        frame, elapsed = asyncio.run(
            benchmark.run_load(payloads, rps)
        )

        rss_after = benchmark.memory_mb(process)

        successful = (
            frame["status"].eq(200)
            & ~frame["fallback"].fillna(False)
        )

        summary = {
            "version": version,
            "target_rps": rps,
            "repeat": repeat + 1,
            "requests": len(frame),
            "elapsed_seconds": elapsed,
            "successful_rps": float(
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
        }

        summary["passed"] = bool(
            summary["p95_http_ms"] <= 100
            and summary["p95_scheduled_ms"] <= 100
            and summary["error_rate"] <= 0.01
            and summary["successful_rps"] >= rps * 0.95
        )

        for key in ["version", "target_rps", "repeat"]:
            frame[key] = summary[key]

        print(
            f"{version} | {rps:3} RPS | "
            f"повтор {repeat + 1} | "
            f"p95={summary['p95_http_ms']:.2f} мс | "
            f"scheduled={summary['p95_scheduled_ms']:.2f} мс | "
            f"факт={summary['successful_rps']:.2f} RPS | "
            f"{'OK' if summary['passed'] else 'FAIL'}",
            flush=True,
        )

        return summary, frame

    finally:
        benchmark.stop_server(process)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    summaries = []
    measurements = []

    for rps in RATES:
        for repeat in range(REPEATS):
            versions = (
                ["v1", "v3"]
                if repeat % 2 == 0
                else ["v3", "v1"]
            )

            for version in versions:
                summary, frame = run_case(
                    version, rps, repeat
                )

                summaries.append(summary)
                measurements.append(frame)

                # Сохраняем промежуточные результаты.
                pd.DataFrame(summaries).to_csv(
                    OUTPUT / "benchmark_partial.csv",
                    index=False,
                )

    table = pd.DataFrame(summaries)

    table.to_csv(
        OUTPUT / "benchmark_summary.csv",
        index=False,
    )

    pd.concat(
        measurements,
        ignore_index=True,
    ).to_csv(
        OUTPUT / "benchmark_raw.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    candidate = table.loc[table["version"] == "v3"]

    artifact = (
        ROOT / "artifacts/generated/retraining"
        / "candidate_v3.joblib"
    )

    report = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "logical_cores": psutil.cpu_count(),
        "ram_gb": psutil.virtual_memory().total / 1024**3,
        "threads": 1,
        "cache_enabled": False,
        "live_monitoring_enabled": False,
        "seed": SEED,
        "workload": "unique",
        "rates": RATES,
        "duration_seconds": DURATION,
        "repeats": REPEATS,
        "warmup_requests": 200,
        "total_runs": len(table),
        "total_requests": int(table["requests"].sum()),
        "candidate_sha256": file_hash(artifact),
        "candidate_runs": len(candidate),
        "candidate_passed_runs": int(
            candidate["passed"].sum()
        ),
        "candidate_all_runs_passed": bool(
            candidate["passed"].all()
        ),
        "candidate_worst_p95_http_ms": float(
            candidate["p95_http_ms"].max()
        ),
        "candidate_worst_p95_scheduled_ms": float(
            candidate["p95_scheduled_ms"].max()
        ),
        "candidate_worst_error_rate": float(
            candidate["error_rate"].max()
        ),
        "candidate_min_throughput_ratio": float(
            (
                candidate["successful_rps"]
                / candidate["target_rps"]
            ).min()
        ),
    }

    save_json(report, OUTPUT / "benchmark.json")

    (OUTPUT / "benchmark_partial.csv").unlink(
        missing_ok=True
    )

    print(json.dumps(
        report, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()