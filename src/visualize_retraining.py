import json

import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.common import ROOT


OUTPUT = ROOT / "reports/retraining"


def read_report(name):
    return json.loads(
        (OUTPUT / name).read_text(encoding="utf-8-sig")
    )


def main():
    data = read_report("data.json")
    evaluation = read_report("evaluation.json")
    decision = read_report("decision.json")
    benchmark = pd.read_csv(
        OUTPUT / "benchmark_summary.csv"
    )

    models = evaluation["models"]
    versions = ["v1", "v2", "v3"]

    colors = ["#7897BD", "#D5A04C", "#399A7A"]

    fig = make_subplots(
        rows=3,
        cols=2,
        vertical_spacing=0.13,
        horizontal_spacing=0.14,
        subplot_titles=[
            "Изменение доли мошенничества",
            "Стоимость ошибок",
            "Качество ранжирования",
            "Использование месячного бюджета",
            "HTTP p95: все повторения",
            "Доверительные интервалы экономии",
        ],
    )

    months = data["monthly_statistics"]

    fig.add_trace(
        go.Scatter(
            x=[f"М{x['month'] + 1}" for x in months],
            y=[x["mean"] * 100 for x in months],
            mode="lines+markers",
            line=dict(color="#7897BD", width=3),
            name="Мошенничество",
        ),
        row=1, col=1,
    )

    fig.add_vrect(
        x0=3.5, x1=6.5,
        fillcolor="#D5A04C",
        opacity=0.10,
        line_width=0,
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=versions,
            y=[models[v]["cost_rub"] for v in versions],
            marker_color=colors,
            name="Стоимость",
        ),
        row=1, col=2,
    )

    fig.add_hline(
        y=models["v1"]["no_review_cost_rub"],
        line_dash="dash",
        line_color="#D96060",
        annotation_text="Без проверок",
        row=1, col=2,
    )

    fig.add_trace(
        go.Bar(
            x=versions,
            y=[models[v]["pr_auc"] for v in versions],
            marker_color=colors,
            name="PR-AUC",
        ),
        row=2, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=versions,
            y=[models[v]["stream_reviews"] for v in versions],
            marker_color=colors,
            name="Проверки",
        ),
        row=2, col=2,
    )

    fig.add_hline(
        y=3000,
        line_dash="dash",
        line_color="#D96060",
        annotation_text="Лимит",
        row=2, col=2,
    )

    for version, color in [
        ("v1", colors[0]),
        ("v3", colors[2]),
    ]:
        subset = benchmark.loc[
            benchmark["version"] == version
        ]

        fig.add_trace(
            go.Scatter(
                x=subset["target_rps"],
                y=subset["p95_http_ms"],
                mode="markers",
                marker=dict(
                    size=10,
                    color=[
                        "#D96060" if value > 100 else color
                        for value in subset["p95_http_ms"]
                    ],
                    opacity=0.85,
                ),
                name=version,
                showlegend=True,
                customdata=subset[["repeat"]],
                hovertemplate=(
                    "Нагрузка: %{x} RPS"
                    "<br>p95: %{y:.2f} мс"
                    "<br>Повтор: %{customdata[0]}"
                    "<extra></extra>"
                ),
            ),
            row=3, col=1,
        )

    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color="#D96060",
        annotation_text="SLO: 100 мс",
        row=3, col=1,
    )

    for key, name, color in [
        ("v1_vs_v3", "v1 → v3", colors[2]),
        ("v2_vs_v3", "v2 → v3", colors[1]),
    ]:
        result = evaluation["comparisons"][key]
        mean = result["mean_saving_per_order"]

        fig.add_trace(
            go.Scatter(
                x=[mean],
                y=[name],
                mode="markers",
                marker=dict(size=12, color=color),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[result["ci_high"] - mean],
                    arrayminus=[mean - result["ci_low"]],
                    color=color,
                    thickness=2,
                ),
                name=name,
                showlegend=False,
            ),
            row=3, col=2,
        )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#D96060",
        row=3, col=2,
    )

    fig.update_yaxes(
        title_text="Доля, %",
        row=1, col=1,
    )

    fig.update_yaxes(
        title_text="Рубли",
        rangemode="tozero",
        row=1, col=2,
    )

    fig.update_yaxes(
        title_text="PR-AUC",
        rangemode="tozero",
        row=2, col=1,
    )

    fig.update_yaxes(
        title_text="Количество",
        row=2, col=2,
    )

    fig.update_yaxes(
        title_text="Задержка, мс",
        type="log",
        range=[0.6, 3.1],
        autorange=False,
        tickmode="array",
        tickvals=[5, 10, 20, 50, 100, 200, 500, 1000],
        ticktext=["5", "10", "20", "50", "100", "200", "500", "1000"],
        row=3, col=1,
    )

    fig.update_xaxes(
        title_text="Целевая нагрузка, RPS",
        row=3, col=1,
    )

    fig.update_xaxes(
        title_text="Экономия, руб. на заказ",
        row=3, col=2,
    )

    statuses = {
        "rejected": "Кандидат отклонён",
        "pending": "Ожидаются проверки",
        "approved_for_shadow": "Допущен к Shadow",
    }

    for trace in fig.data:
        if trace.name not in ["v1", "v3"]:
            trace.showlegend = False

    fig.update_layout(
        template="plotly_dark",
        height=1150,
        title=dict(
            text=(
                "Ordergeist | Цикл переобучения v3"
                "<br><sup>"
                + statuses[decision["status"]]
                + " · Действующая версия: v1"
                + "</sup>"
            ),
            x=0.04,
            y=0.98,
        ),
        margin=dict(l=80, r=55, t=140, b=70),
        legend=dict(
            orientation="h",
            x=1,
            xanchor="right",
            y=1.04,
            yanchor="bottom",
        ),
        font=dict(family="Arial", size=13),
        paper_bgcolor="#101722",
        plot_bgcolor="#151F2E",
    )

    path = OUTPUT / "retraining.html"

    fig.write_html(
        path,
        include_plotlyjs=True,
        full_html=True,
    )

    print(f"Отчёт сохранён: {path}")


if __name__ == "__main__":
    main()