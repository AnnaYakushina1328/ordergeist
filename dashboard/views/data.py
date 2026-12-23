from dashboard.components.ui import translate
import pandas as pd
import streamlit as st

from dashboard.components.storage import load_json, load_csv
from dashboard.components.ui import (
    metrics, number, percent, line, bar, table, historical,
)


def render():
    st.title("Данные и временные выборки")
    historical()

    dataset = st.radio(
        "Набор данных",
        ["full", "quick"],
        format_func=lambda value: {
            "full": "Полный",
            "quick": "Быстрый",
        }[value],
        horizontal=True,
    )

    data = load_json(f"data_{dataset}.json")
    features = load_json(f"features_{dataset}.json")

    metrics([
        ("Заказы", number(data.get("orders"))),
        ("Пользователи", number(data.get("users"))),
        ("Мошенничество", percent(data.get("actual_fraud_rate"))),
        ("Seed", str(data.get("seed", "н/д"))),
    ])

    monthly = pd.DataFrame(data.get("monthly_statistics", []))

    left, right = st.columns(2)

    with left:
        st.subheader("Доля мошенничества")
        line(monthly, "month", "fraud_rate")

    with right:
        st.subheader("Изменение среднего чека")
        line(monthly, "month", "mean_amount")

    st.subheader("Хронологическое разделение")

    statistics = pd.DataFrame.from_dict(
        features.get("statistics", {}),
        orient="index",
    ).reset_index(names="Выборка")

    table(statistics)

    if not statistics.empty:
        maturity = statistics.melt(
            id_vars="Выборка",
            value_vars=["mature_rows", "immature_rows"],
            var_name="Тип метки",
            value_name="Количество",
        )

        maturity["Тип метки"] = maturity["Тип метки"].replace({
            "mature_rows": "Созревшие",
            "immature_rows": "Незрелые",
        })

        bar(maturity, "Выборка", "Количество", "Тип метки")

    st.subheader("Признаки модели")

    st.dataframe(
        pd.DataFrame({
            "Признак": [translate(value) for value in features.get("features", [])],
        }),
        hide_index=True,
        width="stretch",
    )

    st.info(
        "Point-in-time: при построении признаков учитываются "
        "только события, произошедшие и поступившие до момента "
        "принятия решения. Незрелые метки исключаются из обучения."
    )

    if dataset == "full":
        st.subheader("Созревание меток на replay-периоде")

        maturity = load_csv("monitoring/label_maturity.csv")
        line(maturity, "as_of", "ready_fraction")
        table(maturity)

    with st.expander("Контрольные суммы исходных данных"):
        st.json(data.get("sha256", {}))