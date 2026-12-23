import pandas as pd

import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.benchmark import OUTPUT


def main():
    frame = pd.read_csv(
        OUTPUT / "summary_full.csv"
    )

    grouped = frame.groupby(
        ["mode", "workload", "target_rps"],
        as_index=False,
    ).median(numeric_only=True)

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[
            "Задержка p95: повторяющиеся признаки",
            "Задержка p95: уникальные признаки",
            "Фактическая пропускная способность",
            "Потребление оперативной памяти",
            "Эффективность кеширования",
            "Доля технических ошибок",
        ],
        vertical_spacing=0.12,
    )

    colors = {
        "baseline": "#7897BD",
        "optimized": "#35B99A",
    }

    names = {
        "baseline": "До оптимизации",
        "optimized": "После оптимизации",
    }

    for mode in [
        "baseline", "optimized"
    ]:
        for workload, col in [
            ("repeated", 1),
            ("unique", 2),
        ]:
            part = grouped[
                (grouped["mode"] == mode)
                & (grouped["workload"] == workload)
            ]

            fig.add_trace(
                go.Scatter(
                    x=part["target_rps"],
                    y=part["p95_http_ms"],
                    name=names[mode],
                    mode="lines+markers",
                    line=dict(color=colors[mode]),
                    legendgroup=mode,
                    showlegend=col == 1,
                ),
                row=1,
                col=col,
            )

        part = grouped[
            (grouped["mode"] == mode)
            & (grouped["workload"] == "repeated")
        ]

        for metric, row, col in [
            ("actual_rps", 2, 1),
            ("rss_after_mb", 2, 2),
            ("error_rate", 3, 2),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=part["target_rps"],
                    y=part[metric],
                    mode="lines+markers",
                    name=names[mode],
                    line=dict(color=colors[mode]),
                    showlegend=False,
                ),
                row=row,
                col=col,
            )

    for workload, name in [
        ("repeated", "Повторяющиеся"),
        ("unique", "Уникальные"),
    ]:
        part = grouped[
            (grouped["mode"] == "optimized")
            & (grouped["workload"] == workload)
        ]

        fig.add_trace(
            go.Bar(
                x=part["target_rps"],
                y=part["cache_hit_rate"],
                name=name,
            ),
            row=3,
            col=1,
        )

    for col in [1, 2]:
        fig.add_hline(
            y=100,
            line_dash="dash",
            line_color="#EF767A",
            row=1,
            col=col,
        )

        fig.update_yaxes(
            title_text="мс",
            row=1,
            col=col,
        )

    fig.add_trace(
        go.Scatter(
            x=[10, 200],
            y=[10, 200],
            mode="lines",
            line=dict(
                color="#999999",
                dash="dash",
            ),
            name="Целевая нагрузка",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="RPS",
        row=2,
        col=1,
    )

    fig.update_yaxes(
        title_text="МБ",
        row=2,
        col=2,
    )

    fig.update_yaxes(
        tickformat=".0%",
        row=3,
        col=1,
    )

    fig.update_yaxes(
        tickformat=".1%",
        row=3,
        col=2,
    )

    fig.update_xaxes(
        title_text="Целевая нагрузка, RPS"
    )

    fig.update_layout(
        template="plotly_dark",
        height=1250,
        title=(
            "ORDERGEIST"
            "<br><sup>Производительность сервиса</sup>"
        ),
        paper_bgcolor="#121212",
        plot_bgcolor="#121212",
        font=dict(
            family="Segoe UI, Arial",
            size=13,
        ),
        margin=dict(
            l=80, r=60,
            t=120, b=70,
        ),
        legend=dict(
            orientation="h",
            y=1.05,
        ),
    )

    path = OUTPUT / "performance.html"

    fig.write_html(
        path,
        include_plotlyjs=True,
    )

    print("Отчёт сохранён:", path)


if __name__ == "__main__":
    main()
