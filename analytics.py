"""Pandas-based calculations and rule-based savings recommendations."""

from datetime import date

import pandas as pd


def transactions_frame(transactions: list[dict]) -> pd.DataFrame:
    """Convert database rows into a consistently typed DataFrame."""
    columns = ["id", "date", "type", "category", "description", "amount"]
    frame = pd.DataFrame(transactions, columns=columns)
    if frame.empty:
        frame["date"] = pd.to_datetime(frame["date"])
        frame["amount"] = pd.to_numeric(frame["amount"])
        return frame
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce").fillna(0.0)
    return frame


def summary_for_month(frame: pd.DataFrame, month: str) -> dict[str, float]:
    """Calculate income, expenses, and net savings for YYYY-MM."""
    month_rows = frame.loc[frame["date"].dt.strftime("%Y-%m") == month]
    income = float(month_rows.loc[month_rows["type"] == "Income", "amount"].sum())
    expenses = float(month_rows.loc[month_rows["type"] == "Expense", "amount"].sum())
    return {
        "income": income,
        "expenses": expenses,
        "savings": income - expenses,
        "savings_rate": (income - expenses) / income if income else 0.0,
    }


def all_time_summary(frame: pd.DataFrame) -> dict[str, float]:
    """Calculate totals and current balance since the first recorded transaction."""
    income = float(frame.loc[frame["type"] == "Income", "amount"].sum())
    expenses = float(frame.loc[frame["type"] == "Expense", "amount"].sum())
    return {
        "income": income,
        "expenses": expenses,
        "balance": income - expenses,
        "transaction_count": int(len(frame)),
    }


def monthly_cashflow(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a chronological income/expense summary by calendar month."""
    columns = ["month", "Income", "Expenses", "Savings"]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    rows = frame.copy()
    rows["month"] = rows["date"].dt.to_period("M").astype(str)
    grouped = (
        rows.pivot_table(
            index="month",
            columns="type",
            values="amount",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=["Income", "Expense"], fill_value=0)
        .rename(columns={"Expense": "Expenses"})
    )
    grouped["Savings"] = grouped["Income"] - grouped["Expenses"]
    grouped.index.name = "month"
    return grouped.reset_index()[columns].sort_values("month")


def category_spending(frame: pd.DataFrame) -> pd.DataFrame:
    """Return expense totals by category in descending order."""
    expenses = frame.loc[frame["type"] == "Expense"]
    return (
        expenses.groupby("category", as_index=False)["amount"]
        .sum()
        .rename(columns={"amount": "spending"})
        .sort_values("spending", ascending=False)
    )


def spending_recommendations(frame: pd.DataFrame) -> list[dict[str, str | float]]:
    """Create transparent rules-based tips from the latest three data months."""
    expenses = frame.loc[frame["type"] == "Expense"].copy()
    if expenses.empty:
        return []

    latest_month = expenses["date"].max().to_period("M")
    recent_start = latest_month - 2
    recent = expenses.loc[
        expenses["date"].dt.to_period("M").between(recent_start, latest_month)
    ]
    months_observed = max(
        1, recent["date"].dt.to_period("M").nunique()
    )
    category_totals = recent.groupby("category")["amount"].sum().sort_values(
        ascending=False
    )
    recent_total = float(recent["amount"].sum())
    top_category = str(category_totals.index[0])
    top_total = float(category_totals.iloc[0])
    monthly_average = top_total / months_observed
    share = top_total / recent_total if recent_total else 0.0
    potential_savings = monthly_average * 0.10

    recommendations: list[dict[str, str | float]] = [
        {
            "title": f"Review your {top_category.lower()} spending",
            "detail": (
                f"{top_category} was your largest expense category in the "
                f"latest {months_observed} month(s): "
                f"{format_inr(top_total)} total, about "
                f"{format_inr(monthly_average)} per month "
                f"({share:.0%} of recorded spending). Reducing this category "
                f"by 10% could free about {format_inr(potential_savings)} monthly."
            ),
            "monthly_saving": potential_savings,
        }
    ]

    income = frame.loc[
        (frame["type"] == "Income")
        & (frame["date"].dt.to_period("M").between(recent_start, latest_month)),
        "amount",
    ].sum()
    monthly_income = float(income) / months_observed
    monthly_expenses = recent_total / months_observed
    if monthly_income > 0:
        savings_rate = (monthly_income - monthly_expenses) / monthly_income
        if savings_rate < 0.20:
            recommendations.append(
                {
                    "title": "Build a little more monthly breathing room",
                    "detail": (
                        f"Your recorded savings rate over the same period was "
                        f"{savings_rate:.0%}. A common planning starting point "
                        "is to work toward saving 20% of income; this is a "
                        "guideline, not a financial guarantee."
                    ),
                    "monthly_saving": 0.0,
                }
            )
        else:
            recommendations.append(
                {
                    "title": "Keep your savings habit going",
                    "detail": (
                        f"You kept about {savings_rate:.0%} of recorded income "
                        "after expenses over this period. Consider directing "
                        "part of that surplus toward a goal or emergency fund."
                    ),
                    "monthly_saving": 0.0,
                }
            )
    else:
        recommendations.append(
            {
                "title": "Add income records for a fuller picture",
                "detail": (
                    "No income was recorded in the latest spending period, so "
                    "a savings rate cannot be calculated from this data."
                ),
                "monthly_saving": 0.0,
            }
        )
    return recommendations


def available_months(frame: pd.DataFrame) -> list[str]:
    """Return available months newest first, including the current month."""
    months = set(frame["date"].dt.strftime("%Y-%m").dropna().tolist())
    months.add(date.today().strftime("%Y-%m"))
    return sorted(months, reverse=True)


def format_inr(amount: float) -> str:
    """Format an amount as Indian Rupees without relying on system locales."""
    return f"₹{amount:,.0f}"
