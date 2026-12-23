from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def main():
    root = Path("reports/rollout")

    data = pd.read_csv(
        root / "windows.csv"
    )

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[
            "Распределение трафика",
            "Доля технических ошибок кандидата",
            "Теневые прогнозы",
            "Симулированная задержка p95",
            "Остаток бюджета проверок",
            "Последовательные нарушения",
        ],
        vertical_spacing=0.12,
    )

    fig.add_trace(
        go.Bar(
            x=data["minute"],
            y=(
                data["requests"]
                - data["candidate_requests"]
            ),
            name="Стабильная v1",
            marker_color="#7897BD",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=data["minute"],
            y=data["candidate_requests"],
            name="Кандидат v2",
            marker_color="#35B99A",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=data["minute"],
            y=data["candidate_error_rate"],
            name="Ошибки v2",
            mode="lines+markers",
            line=dict(color="#EF767A"),
        ),
        row=1, col=2,
    )

    fig.add_hline(
        y=0.01,
        line_dash="dash",
        line_color="#EF767A",
        row=1, col=2,
    )

    fig.add_trace(
        go.Bar(
            x=data["minute"],
            y=data["shadow_requests"],
            name="Теневые прогнозы",
            marker_color="#A194D1",
        ),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=data["minute"],
            y=data["p95_ms_simulated"],
            name="Общий p95",
            mode="lines+markers",
            line=dict(color="#7897BD"),
        ),
        row=2, col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=data["minute"],
            y=data["candidate_p95_ms_simulated"],
            name="p95 кандидата",
            mode="lines+markers",
            line=dict(color="#35B99A"),
        ),
        row=2, col=2,
    )

    fig.add_hline(
        y=100,
        line_dash="dash",
        line_color="#EF767A",
        row=2, col=2,
    )

    fig.add_trace(
        go.Scatter(
            x=data["minute"],
            y=data["budget_after"],
            name="Остаток бюджета",
            mode="lines+markers",
            line=dict(color="#D4A64D"),
        ),
        row=3, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=data["minute"],
            y=data["error_streak"],
            name="Нарушения подряд",
            marker_color="#EF767A",
        ),
        row=3, col=2,
    )

    rollback = data[
        data["guardrail_decision"] == "rollback"
    ]

    for minute in rollback["minute"]:
        fig.add_vline(
            x=minute + 0.5,
            line_dash="dash",
            line_color="#EF767A",
        )

    for row in range(1, 4):
        for col in range(1, 3):
            fig.add_vrect(
                x0=8.5,
                x1=10.5,
                fillcolor="#EF767A",
                opacity=0.08,
                line_width=0,
                row=row,
                col=col,
            )

    fig.update_yaxes(
        tickformat=".0%",
        row=1, col=2,
    )

    fig.update_xaxes(
        title_text="Виртуальная минута",
        dtick=1,
    )

    fig.update_layout(
        template="plotly_dark",
        barmode="stack",
        height=1250,
        title=(
            "ORDERGEIST"
            "<br><sup>"
            "Управление выпуском моделей и автоматический откат"
            "</sup>"
        ),
        paper_bgcolor="#121212",
        plot_bgcolor="#121212",
        font=dict(
            family="Segoe UI, Arial",
            size=13,
        ),
        margin=dict(
            l=80, r=60,
            t=150, b=70,
        ),
        legend=dict(
            orientation="h",
            y=1.08,
        ),
    )


    fig.update_layout(
        height=1350,
        title=dict(
            text=(
                "ORDERGEIST"
                "<br><sup>"
                "Управление выпуском моделей и автоматический откат"
                "</sup>"
            ),
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            font=dict(size=24),
        ),
        margin=dict(
            l=85,
            r=60,
            t=135,
            b=150,
        ),
        legend=dict(
            orientation="h",
            x=0.5,
            y=-0.08,
            xanchor="center",
            yanchor="top",
            traceorder="normal",
        ),
    )

    fig.update_yaxes(
        title_text="Заказы",
        row=1, col=1,
    )

    fig.update_yaxes(
        title_text="Доля ошибок",
        row=1, col=2,
    )

    fig.update_yaxes(
        title_text="Прогнозы",
        row=2, col=1,
    )

    fig.update_yaxes(
        title_text="Миллисекунды",
        range=[0, 110],
        row=2, col=2,
    )

    fig.update_yaxes(
        title_text="Проверки",
        row=3, col=1,
    )

    fig.update_yaxes(
        title_text="Количество окон",
        dtick=1,
        row=3, col=2,
    )

    fig.write_html(
        root / "release.html",
        include_plotlyjs=True,
    )

    print("Интерактивный отчёт сформирован")


if __name__ == "__main__":
    main()
