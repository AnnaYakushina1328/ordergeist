from dashboard.components.ui import translate
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.storage import (
    load_json, load_csv, download_report,
)
from dashboard.components.ui import (
    metrics, number, rubles, table, bar, chart, historical,
)


def render():
    st.title("Обучение и оценка моделей")
    historical()

    training = load_json("evaluation/training_full.json")
    test = load_json("evaluation/test_full.json")

    validation = load_csv("evaluation/ladder_full.csv")
    comparison = load_csv("evaluation/test_models_full.csv")

    metrics([
        ("Выбранная модель", translate(training.get("selected_model", "н/д"))),
        ("Порог", number(training.get("selected_threshold"), 6)),
        ("Закрытый тест", number(test.get("test_rows"))),
        ("Лимит проверок", number(test.get("test_review_limit"))),
    ])

    tabs = st.tabs([
        "Валидация",
        "Закрытый тест",
        "Калибровка",
        "Сегменты",
        "Доверительный интервал",
    ])

    with tabs[0]:
        st.subheader("Лестница моделей")

        table(validation, [
            "model", "pr_auc", "roc_auc", "cost_rub",
            "saved_rub", "threshold", "reviews",
            "size_bytes", "fit_seconds",
        ])

        bar(validation, "model", "cost_rub", "model")

        st.caption(
            "Выбор модели выполнен на валидации, "
            "до открытия финального теста."
        )

    with tabs[1]:
        table(comparison, [
            "model", "pr_auc", "roc_auc", "recall",
            "precision", "cost_rub", "saved_rub", "reviews",
        ])

        left, right = st.columns(2)

        with left:
            st.subheader("Стоимость ошибок")
            bar(comparison, "model", "cost_rub", "model")

        with right:
            st.subheader("Экономия относительно отсутствия проверок")
            bar(comparison, "model", "saved_rub", "model")

        st.info(
            "Результаты теста не используются для повторного "
            "выбора модели или настройки порога."
        )

    with tabs[2]:
        calibration = load_csv("evaluation/calibration_full.csv")

        if not calibration.empty:
            fig = go.Figure()

            fig.add_scatter(
                x=calibration["mean_probability"],
                y=calibration["actual_fraud_rate"],
                mode="lines+markers",
                name="Фактическая калибровка",
                line=dict(color="#62C6AC"),
            )

            maximum = max(
                calibration["mean_probability"].max(),
                calibration["actual_fraud_rate"].max(),
            )

            fig.add_scatter(
                x=[0, maximum],
                y=[0, maximum],
                mode="lines",
                name="Идеальная калибровка",
                line=dict(dash="dash", color="#9CAFC6"),
            )

            fig.update_xaxes(title="Средняя вероятность", tickformat=".2%")
            fig.update_yaxes(title="Фактическая доля мошенничества", tickformat=".2%")
            chart(fig, height=420)

        table(calibration)

    with tabs[3]:
        slices = load_csv("evaluation/slices_full.csv")

        table(slices, [
            "slice", "status", "rows", "positives",
            "recall", "precision", "pr_auc", "saved_rub",
        ])

        bar(slices, "slice", "recall")

        st.caption(
            "Пустые сегменты и сегменты с малым числом "
            "положительных примеров требуют осторожной интерпретации."
        )

    with tabs[4]:
        bootstrap = test.get("bootstrap", {})

        if bootstrap:
            mean = bootstrap["mean_saving_per_order"]
            low = bootstrap["ci_low"]
            high = bootstrap["ci_high"]

            metrics([
                ("Экономия на заказ", rubles(mean, 3)),
                ("Нижняя граница", number(low, 3)),
                ("Верхняя граница", number(high, 3)),
            ])

            fig = go.Figure()

            fig.add_scatter(
                x=[mean],
                y=["Выбранная модель"],
                mode="markers",
                marker=dict(size=14, color="#62C6AC"),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[high - mean],
                    arrayminus=[mean - low],
                    thickness=3,
                ),
            )

            fig.add_vline(x=0, line_dash="dash")
            fig.update_xaxes(title="Экономия, руб. на заказ")
            chart(fig, height=240)

            st.write(
                f"Парный bootstrap по пользователям: "
                f"{bootstrap['iterations']} повторов."
            )

            if low <= 0 <= high:
                st.warning(
                    "Интервал включает ноль. "
                    "Статистически значимый эффект не установлен."
                )

    download_report("evaluation/evaluation_full.html")