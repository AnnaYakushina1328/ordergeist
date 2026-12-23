import streamlit as st

from dashboard.components.storage import (
    load_csv, load_json, download_report,
)
from dashboard.components.ui import (
    metrics, number, percent, line, table, historical,
)


def render():
    st.title("Производительность")
    historical()

    frame = load_csv("benchmark/summary_full.csv")
    environment = load_json("benchmark/environment_full.json")
    equivalence = load_json("benchmark/equivalence.json")

    if frame.empty:
        return

    workload = st.selectbox(
        "Профиль нагрузки",
        sorted(frame["workload"].unique()),
    )

    selected = frame[frame["workload"] == workload]

    aggregated = (
        selected.groupby(
            ["mode", "target_rps"],
            as_index=False,
        )[
            [
                "median_http_ms",
                "p95_http_ms",
                "p95_scheduled_ms",
                "successful_rps",
                "error_rate",
            ]
        ].median()
    )

    metrics([
        ("Эксперименты", number(len(frame))),
        ("Максимальная нагрузка", number(frame["target_rps"].max())),
        ("Успешные прогоны", percent(frame["passed"].mean())),
        ("SLO p95", "100 мс"),
    ])

    left, right = st.columns(2)

    with left:
        st.subheader("HTTP p95")
        line(
            aggregated, "target_rps", "p95_http_ms",
            "mode", limit=100,
        )

    with right:
        st.subheader("p95 с ожиданием отправки")
        line(
            aggregated, "target_rps", "p95_scheduled_ms",
            "mode", limit=100,
        )

    st.subheader("Пропускная способность")

    line(
        aggregated, "target_rps",
        "successful_rps", "mode",
    )

    st.subheader("Отдельные повторы")

    table(selected, [
        "mode", "target_rps", "repeat", "successful_rps",
        "median_http_ms", "p95_http_ms", "p95_scheduled_ms",
        "error_rate", "cache_hit_rate", "passed",
    ])

    st.subheader("Эквивалентность оптимизации")

    st.write(
        "Максимальное различие вероятностей:",
        equivalence.get("max_probability_difference", "н/д"),
    )

    st.write(
        "Совпадение пороговых решений:",
        equivalence.get("same_threshold_decisions", "н/д"),
    )

    st.info(
        "Кэширование ускоряет повторяющиеся вычисления, "
        "но не гарантирует улучшения HTTP-задержки "
        "при уникальных запросах. Кэш отключён по умолчанию."
    )

    with st.expander("Окружение эксперимента"):
        st.json(environment)

    download_report("benchmark/performance.html")