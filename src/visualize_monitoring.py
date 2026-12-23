from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


OUTPUT = Path("reports/monitoring")


def main():
    windows = pd.read_csv(
        OUTPUT / "incident_windows.csv"
    )

    drift = pd.read_csv(
        OUTPUT / "drift.csv"
    )

    maturity = pd.read_csv(
        OUTPUT / "label_maturity.csv"
    )

    quality = pd.read_csv(
        OUTPUT / "delayed_quality.csv"
    )

    names = {
        "baseline": "Норма",
        "contract_break": "Сбой контракта",
        "contract_recovery": "Восстановление",
        "distribution_shift": "Дрейф",
        "shift_confirmation": "Повторный дрейф",
    }

    windows["name"] = windows["phase"].map(names)

    latest = quality.loc[
        quality["as_of"] == quality["as_of"].max()
    ].copy()

    latest["date"] = pd.to_datetime(
        latest["cohort"]
    ).dt.strftime("%d.%m")

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=[
            "Нарушения контракта и fallback",
            "Расходование бюджета",
            "Дрейф признаков",
            "Количество сигналов",
            "Созревание меток",
            "Качество по созревшим когортам",
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.12,
    )

    for column, title, color in [
        ("invalid_rate", "Ошибочные данные", "#F87171"),
        ("fallback_rate", "Fallback", "#FBBF24"),
    ]:
        fig.add_trace(
            go.Bar(
                x=windows["name"],
                y=windows[column] * 100,
                name=title,
                marker_color=color,
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=windows["name"],
            y=windows["budget_used"],
            name="Использовано проверок",
            mode="lines+markers",
            line=dict(color="#60A5FA", width=3),
        ),
        row=1, col=2,
    )

    fig.add_hline(
        y=3000,
        line_dash="dash",
        line_color="#F87171",
        annotation_text="Лимит",
        row=1, col=2,
    )

    for feature, group in drift.groupby("feature"):
        fig.add_trace(
            go.Scatter(
                x=group["phase"].map(names),
                y=group["psi"],
                mode="lines+markers",
                name=feature,
            ),
            row=2, col=1,
        )

    fig.add_hline(
        y=0.25,
        line_dash="dash",
        line_color="#F87171",
        row=2, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=windows["name"],
            y=windows["signals"],
            name="Сигналы",
            marker_color="#FBBF24",
        ),
        row=2, col=2,
    )

    dates = pd.to_datetime(
        maturity["as_of"]
    ).dt.strftime("%d.%m")

    fig.add_trace(
        go.Bar(
            x=dates,
            y=maturity["mature_orders"],
            name="Доступные метки",
            marker_color="#34D399",
        ),
        row=3, col=1,
    )

    fig.add_trace(
        go.Bar(
            x=dates,
            y=maturity["immature_orders"],
            name="Ожидающие метки",
            marker_color="#64748B",
        ),
        row=3, col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=latest["date"],
            y=latest["pr_auc"],
            mode="lines+markers",
            name="PR-AUC",
            line=dict(color="#34D399"),
        ),
        row=3, col=2,
    )

    fig.update_yaxes(
        title_text="Доля, %",
        row=1, col=1,
    )

    fig.update_yaxes(
        title_text="Ручные проверки",
        row=1, col=2,
    )

    fig.update_yaxes(
        title_text="PSI",
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        title={
            "text": (
                "ORDERGEIST | Мониторинг и расследование"
                "<br><sup>Контракт данных, дрейф, "
                "бюджет и отложенное качество</sup>"
            ),
            "x": 0.04,
        },
        height=1200,
        paper_bgcolor="#101827",
        plot_bgcolor="#172235",
        font=dict(
            family="Arial",
            size=12,
        ),
        legend=dict(
            orientation="h",
            y=-0.08,
        ),
        margin=dict(
            l=65, r=45, t=120, b=160
        ),
    )

    fig.write_html(
        OUTPUT / "monitoring.html",
        include_plotlyjs=True,
    )

    print("Интерактивный отчёт создан")


if __name__ == "__main__":
    main()
