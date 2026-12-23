import argparse
import json

import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.common import ROOT


def build_report(quick=False):
    name = "quick" if quick else "full"

    directory = ROOT / "reports" / "evaluation"

    models = pd.read_csv(
        directory / f"test_models_{name}.csv"
    )

    slices = pd.read_csv(
        directory / f"slices_{name}.csv"
    )

    calibration = pd.read_csv(
        directory / f"calibration_{name}.csv"
    )

    summary = json.loads(
        (directory / f"test_{name}.json").read_text(
            encoding="utf-8"
        )
    )

    names = {
        "no_review": "Без проверок",
        "rule": "Простое правило",
        "logistic": "Логистическая регрессия",
        "boosting": "Градиентный бустинг",
    }

    slice_names = {
        "all": "Все заказы",
        "new_accounts": "Новые аккаунты",
        "existing_accounts": "Остальные аккаунты",
        "expensive_orders": "Дорогие заказы",
        "high_device_risk": "Высокий риск",
        "frequent_orders": "Частые заказы",
        "missing_device": "Нет оценки устройства",
        "frequent_and_risky": "Частые и рискованные",
        "payment_card": "Оплата картой",
        "payment_sbp": "СБП",
        "payment_cash": "Наложенный платёж",
    }

    fig = make_subplots(
        rows=3,
        cols=2,

        subplot_titles=[
            "Стоимость ошибок",
            "Экономия относительно отсутствия проверок",
            "Калибровка вероятностей",
            "Полнота по группам заказов",
            "Доверительный интервал экономии",
            "Использование месячного бюджета",
        ],

        vertical_spacing=0.13,
        horizontal_spacing=0.16,
    )

    colors = [
        "#35b99a"
        if model == summary["selected_model"]
        else "#6f8fbd"
        for model in models["model"]
    ]

    fig.add_trace(
        go.Bar(
            x=models["model"].map(names),
            y=models["cost_rub"],
            marker_color=colors,
            name="Стоимость",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=models["model"].map(names),
            y=models["saved_rub"],
            marker_color=[
                "#35b99a" if value >= 0 else "#ef767a"
                for value in models["saved_rub"]
            ],
            name="Экономия",
        ),
        row=1,
        col=2,
    )

    upper = max(
        calibration["mean_probability"].max(),
        calibration["actual_fraud_rate"].max(),
    ) * 1.1

    fig.add_trace(
        go.Scatter(
            x=[0, upper],
            y=[0, upper],
            mode="lines",
            line=dict(dash="dash", color="#999999"),
            name="Идеальная калибровка",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=calibration["mean_probability"],
            y=calibration["actual_fraud_rate"],
            mode="lines+markers",
            marker=dict(size=9, color="#35b99a"),
            name="Ordergeist",
            customdata=calibration[["rows", "positives"]],
            hovertemplate=(
                "Прогноз: %{x:.3%}<br>"
                "Факт: %{y:.3%}<br>"
                "Заказов: %{customdata[0]}<br>"
                "Нарушений: %{customdata[1]}"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=slices["slice"].map(slice_names),
            x=slices["recall"] * 100,
            orientation="h",
            marker_color=[
                "#d9a441"
                if status != "ok"
                else "#35b99a"
                for status in slices["status"]
            ],
            name="Полнота",
        ),
        row=2,
        col=2,
    )

    ci = summary["bootstrap"]

    mean = ci["mean_saving_per_order"]

    fig.add_trace(
        go.Scatter(
            x=[mean],
            y=["Экономия"],
            mode="markers",
            marker=dict(size=14, color="#35b99a"),

            error_x=dict(
                type="data",
                symmetric=False,
                array=[max(0, ci["ci_high"] - mean)],
                arrayminus=[max(0, mean - ci["ci_low"])],
            ),
        ),
        row=3,
        col=1,
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#ef767a",
        row=3,
        col=1,
    )

    replay = summary["replay"]

    fig.add_trace(
        go.Bar(
            x=[
                "Лимит",
                "Проверено",
                "Не хватило бюджета",
            ],

            y=[
                replay["monthly_limit"],
                replay["reviews"],
                replay["overflow"],
            ],

            marker_color=[
                "#6f8fbd",
                "#35b99a",
                "#ef767a",
            ],
        ),
        row=3,
        col=2,
    )

    fig.update_xaxes(
        tickformat=".1%",
        row=2,
        col=1,
    )

    fig.update_yaxes(
        tickformat=".1%",
        row=2,
        col=1,
    )

    fig.update_xaxes(
        ticksuffix="%",
        row=2,
        col=2,
    )

    fig.update_xaxes(
        title_text="Рублей на заказ",
        row=3,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        title={
            "text": (
                "ORDERGEIST"
                "<br><sup>Оценка на закрытом тесте</sup>"
            ),
            "x": 0.04,
        },

        height=1250,
        showlegend=False,

        margin=dict(
            l=90,
            r=60,
            t=110,
            b=70,
        ),
    )

    path = directory / f"evaluation_{name}.html"

    fig.write_html(
        path,
        include_plotlyjs=True,
    )

    print(f"Отчёт сохранён: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    build_report(quick=args.quick)
