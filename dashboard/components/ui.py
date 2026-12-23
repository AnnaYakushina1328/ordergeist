import pandas as pd
import plotly.express as px
import streamlit as st


COLORS = [
    "#62C6AC",
    "#729FE8",
    "#E5B76C",
    "#CB8CE5",
    "#E58B8B",
    "#9CAFC6",
]


LABELS = {
    "model": "Модель",
    "version": "Версия",
    "month": "Месяц",
    "orders": "Заказы",
    "rows": "Наблюдения",
    "positives": "Мошеннические заказы",
    "fraud_rate": "Доля мошенничества",
    "fraud": "Мошенничество",
    "cost_rub": "Стоимость ошибок, руб.",
    "saved_rub": "Экономия, руб.",
    "reviews": "Ручные проверки",
    "review_rate": "Доля проверок",
    "recall": "Полнота",
    "precision": "Точность",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "brier": "Brier score",
    "threshold": "Порог",
    "tp": "TP",
    "fp": "FP",
    "fn": "FN",
    "tn": "TN",
    "target_rps": "Целевая нагрузка, RPS",
    "successful_rps": "Успешные запросы/с",
    "p95_http_ms": "HTTP p95, мс",
    "p95_scheduled_ms": "p95 с ожиданием, мс",
    "median_http_ms": "HTTP медиана, мс",
    "error_rate": "Доля ошибок",
    "candidate_error_rate": "Ошибки кандидата",
    "fallback_rate": "Доля fallback",
    "invalid_rate": "Некорректные данные",
    "budget_used": "Использовано проверок",
    "budget_remaining": "Остаток бюджета",
    "candidate_requests": "Запросы кандидата",
    "shadow_requests": "Теневые прогнозы",
    "ready_fraction": "Доля созревших меток",
    "feature": "Признак",
    "psi": "PSI",
    "window": "Окно",
    "minute": "Виртуальная минута",
    "status": "Статус",
    "passed": "Критерии выполнены",
    "repeat": "Повтор",
    "mode": "Режим",
    "workload": "Профиль нагрузки",
    "slice": "Сегмент",
    "cohort": "Когорта",
    "phase": "Фаза",
    "mean_probability": "Средний прогноз",
    "actual_fraud_rate": "Фактическая доля",
    "as_of": "Дата наблюдения",
    "mean_amount": "Средняя сумма, руб.",
    "mean_device_risk": "Средний риск устройства",
}



LABELS.update({
    "period_start": "Начало периода",
    "period_end": "Конец периода",
    "label_cutoff": "Граница созревания меток",
    "total_rows": "Всего строк",
    "mature_rows": "Созревшие метки",
    "immature_rows": "Незрелые метки",
    "excluded_rows": "Исключено строк",
    "saved_rows": "Сохранено строк",
    "known_fraud": "Известное мошенничество",
    "missing_device_rate": "Доля отсутствующих данных устройства",
    "size_bytes": "Размер модели, байт",
    "fit_seconds": "Обучение, с",
    "log_loss": "Логарифмическая потеря",
    "ece": "Ошибка калибровки",
    "users": "Пользователи",
    "iterations": "Повторы bootstrap",
    "confidence": "Доверительная вероятность",
    "seed": "Seed",
    "ci_low": "Нижняя граница",
    "ci_high": "Верхняя граница",
    "mean_saving_per_order": "Экономия на заказ, руб.",
    "positive_effect_confirmed": "Эффект подтверждён",
    "stream_orders": "Заказы в потоке",
    "stream_reviews": "Проверки в потоке",
    "mature_orders": "Заказы с созревшими метками",
    "immature_orders": "Заказы с незрелыми метками",
    "label_ready_fraction": "Доля созревших меток",
    "budget_limit": "Лимит проверок",
    "budget_overflow": "Отказы из-за лимита",
    "threshold_candidates": "Кандидаты на проверку",
    "cost_per_order_rub": "Стоимость ошибок на заказ, руб.",
    "no_review_cost_rub": "Стоимость без проверок, руб.",
    "requests": "Запросы",
    "elapsed_seconds": "Продолжительность, с",
    "p99_http_ms": "HTTP p99, мс",
    "rss_before_mb": "Память до, МБ",
    "rss_after_mb": "Память после, МБ",
    "candidate_share": "Доля кандидата",
    "errors": "Ошибки",
    "mode_before": "Режим до",
    "mode_after": "Режим после",
    "guardrail_decision": "Решение контроля",
    "guardrail_reason": "Причина решения",
    "error_streak": "Последовательные нарушения",
    "budget_before": "Бюджет до",
    "budget_after": "Бюджет после",
    "queue_size": "Размер очереди",
    "p95_ms_simulated": "Симулированный p95, мс",
    "candidate_p95_ms_simulated": "Симулированный p95 кандидата, мс",
    "severity": "Уровень сигнала",
    "signal": "Сигнал",
    "message": "Сообщение",
    "samples": "Наблюдения",
    "amount_rub": "Сумма заказа",
    "account_age_days": "Возраст аккаунта",
    "payment_method": "Способ оплаты",
    "orders_last_hour": "Заказы за последний час",
    "device_risk": "Риск устройства",
    "device_missing": "Отсутствие данных устройства",
})

VALUE_LABELS = {
    "rule": "Модель на правилах",
    "logistic": "Логистическая регрессия",
    "boosting": "Градиентный бустинг",
    "baseline": "Без кэша",
    "optimized": "С кэшем",
    "repeated": "Повторяющиеся",
    "unique": "Уникальные",
    "train": "Обучение",
    "validation": "Валидация",
    "test": "Закрытый тест",
    "replay": "Воспроизведение потока",
    "calibration": "Калибровка",
    "selection": "Выбор модели",
    "evaluation": "Независимая оценка",
    "stable": "Стабильный режим",
    "shadow": "Теневой режим",
    "canary": "Канареечный режим",
    "rollback": "Откат",
    "recovery": "Восстановление",
    "incident": "Инцидент",
    "healthy_canary": "Штатный canary",
    "manual_review": "Ручная проверка",
    "allow": "Пропустить заказ",
    "below_threshold": "Риск ниже порога",
    "budget_exhausted": "Бюджет исчерпан",
    "queue_full": "Очередь заполнена",
    "queue_overflow": "Очередь заполнена",
    "feature_timeout": "Превышено время получения признаков",
    "feature_error": "Ошибка получения признаков",
    "prediction_error": "Ошибка модели",
    "rejected": "Кандидат отклонён",
    "approved_for_shadow": "Допущен к теневому эксперименту",
    "pending": "Ожидает проверки",
    "warning": "Предупреждение",
    "critical": "Критический",
    "ok": "Норма",
    "hold": "Удержание текущего режима",
    "mature": "Метки созрели",
    "partial": "Метки созрели частично",
    "waiting": "Ожидание меток",
    "new_accounts": "Новые аккаунты",
    "high_amount": "Крупные заказы",
    "high_device_risk": "Высокий риск устройства",
    "frequent_orders": "Частые заказы",
    "frequent_and_risky": "Частые заказы с высоким риском",
    "amount_rub": "Сумма заказа",
    "account_age_days": "Возраст аккаунта",
    "payment_method": "Способ оплаты",
    "orders_last_hour": "Заказы за последний час",
    "device_risk": "Риск устройства",
    "device_missing": "Отсутствие данных устройства",
}

PERCENT_COLUMNS = {
    "fraud_rate", "actual_fraud_rate",
    "review_rate", "recall", "precision",
    "error_rate", "candidate_error_rate",
    "fallback_rate", "invalid_rate",
    "ready_fraction", "label_ready_fraction",
    "missing_device_rate", "missing_rate",
    "unknown_category_rate", "candidate_share",
    "mean_probability", "confidence",
    "budget_utilization", "queue_utilization",
    "allowed_review_rate", "actual_review_rate",
}

CATEGORY_COLUMNS = {
    "model", "mode", "workload", "phase",
    "status", "feature", "slice",
    "mode_before", "mode_after",
    "guardrail_decision", "Выборка", "Признак",
}


def translate(value):
    if isinstance(value, str):
        return VALUE_LABELS.get(value, value)
    return value


def display_frame(frame):
    result = frame.copy()

    for column in result.columns:
        if column in CATEGORY_COLUMNS:
            result[column] = result[column].map(translate)

    return result


def display_table(frame):
    result = display_frame(frame)

    for column in result.columns:
        if column in PERCENT_COLUMNS:
            result[column] = result[column].map(
                lambda value: (
                    "н/д" if pd.isna(value)
                    else f"{float(value):.2%}".replace(".", ",")
                )
            )
        elif pd.api.types.is_bool_dtype(result[column]):
            result[column] = result[column].map({
                True: "Да",
                False: "Нет",
            })

    return result.rename(columns=LABELS)


def number(value, digits=0):
    if value is None:
        return "н/д"

    try:
        if pd.isna(value):
            return "н/д"
        return f"{value:,.{digits}f}".replace(",", " ")
    except (TypeError, ValueError):
        return str(value)


def percent(value):
    if value is None or pd.isna(value):
        return "н/д"
    return f"{float(value):.2%}".replace(".", ",")


def rubles(value, digits=0):
    return f"{number(value, digits)} ₽" if value is not None else "н/д"


def metrics(items):
    columns = st.columns(len(items))

    for column, (label, value) in zip(columns, items):
        column.metric(label, value)


def table(frame, columns=None):
    if frame.empty:
        st.info("Нет данных для отображения.")
        return

    if columns:
        frame = frame[
            [column for column in columns if column in frame.columns]
        ]

    st.dataframe(
        display_table(frame),
        width="stretch",
        hide_index=True,
    )


def chart(fig, height=350):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=35, b=20),
        font=dict(color="#E8EDF4"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    st.plotly_chart(fig, width="stretch")


def line(frame, x, y, color=None, limit=None):
    required = [x, y] + ([color] if color else [])

    if frame.empty or not set(required).issubset(frame.columns):
        st.info("Недостаточно данных для графика.")
        return

    fig = px.line(
        display_frame(frame).sort_values(x),
        x=x,
        y=y,
        color=color,
        markers=True,
        labels=LABELS,
        color_discrete_sequence=COLORS,
    )

    if limit is not None:
        fig.add_hline(
            y=limit,
            line_dash="dash",
            line_color="#E58B8B",
            annotation_text=(
                f"Ограничение: {percent(limit)}"
                if y in PERCENT_COLUMNS
                else f"Ограничение: {limit}"
            ),
        )

    if y in PERCENT_COLUMNS:
        fig.update_yaxes(tickformat=".1%")
        fig.update_traces(
            hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>"
        )

    if x in {"month", "minute", "window"}:
        fig.update_xaxes(dtick=1)

    chart(fig)


def bar(frame, x, y, color=None):
    required = [x, y] + ([color] if color else [])

    if frame.empty or not set(required).issubset(frame.columns):
        st.info("Недостаточно данных для графика.")
        return

    fig = px.bar(
        display_frame(frame),
        x=x,
        y=y,
        color=color,
        barmode="group",
        labels=LABELS,
        color_discrete_sequence=COLORS,
    )

    if y in PERCENT_COLUMNS:
        fig.update_yaxes(tickformat=".1%")
        fig.update_traces(
            hovertemplate="%{x}<br>%{y:.2%}<extra>%{fullData.name}</extra>"
        )

    chart(fig)


def historical():
    st.caption(
        "Сохранённые результаты локального эксперимента. "
        "Не являются текущими производственными метриками."
    )