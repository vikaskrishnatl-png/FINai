"""FinAI: a local, demo-ready personal finance dashboard."""

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database
from analytics import (
    all_time_summary,
    available_months,
    category_spending,
    format_inr,
    monthly_cashflow,
    spending_recommendations,
    summary_for_month,
    transactions_frame,
)
from ml_model import predict_category


st.set_page_config(
    page_title="FinAI | Personal Finance",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

database.init_db()
transactions = database.list_transactions()
frame = transactions_frame(transactions)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
        html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
        .stApp { background: #f5f7fa; }
        [data-testid="stSidebar"] { background: #101d32; }
        [data-testid="stSidebar"] * { color: #edf4ff; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .35rem 0; }
        .brand { font: 800 1.65rem 'Manrope', sans-serif; color: #fff; letter-spacing: -.06em; }
        .brand span { color: #42d4b0; }
        .eyebrow { color: #75839b; text-transform: uppercase; letter-spacing: .13em; font-size: .73rem; font-weight: 700; }
        .page-title { color: #14243b; font: 800 2rem 'Manrope', sans-serif; letter-spacing: -.045em; margin: .15rem 0 .2rem; }
        .page-subtitle { color: #738097; margin-bottom: 1.3rem; }
        .metric-card { background: #fff; border: 1px solid #e8edf3; border-radius: 16px; padding: 18px 20px; box-shadow: 0 5px 20px rgba(20,36,59,.035); }
        .metric-label { color: #718098; font-size: .8rem; font-weight: 600; }
        .metric-value { color: #172b4d; font: 800 1.55rem 'Manrope', sans-serif; margin-top: 6px; }
        .metric-note { color: #99a4b4; font-size: .76rem; margin-top: 3px; }
        .section-title { color: #172b4d; font: 700 1.13rem 'Manrope', sans-serif; margin: .3rem 0 .8rem; }
        .tip-card { background: white; border: 1px solid #e8edf3; border-left: 4px solid #16a085; border-radius: 12px; padding: 16px 18px; margin: 10px 0; }
        .tip-title { color: #172b4d; font-weight: 700; margin-bottom: 5px; }
        .tip-detail { color: #66758c; font-size: .92rem; line-height: 1.55; }
        div[data-testid="stMetric"] { background: #fff; border: 1px solid #e8edf3; border-radius: 16px; padding: 17px 19px; box-shadow: 0 5px 20px rgba(20,36,59,.035); }
        div[data-testid="stMetricLabel"] { color: #718098; }
        div[data-testid="stMetricValue"] { color: #172b4d; font-family: 'Manrope', sans-serif; }
        div[data-testid="stForm"] { background: white; border: 1px solid #e8edf3; border-radius: 14px; padding: 20px; }
        .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { background: #16a085; border-color: #16a085; }
        @media (max-width: 700px) { .page-title { font-size: 1.6rem; } .metric-value { font-size: 1.3rem; } }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_heading(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="eyebrow">PERSONAL FINANCE / FINAI</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def chart_layout(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=24, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color="#6d7b91"),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#e8edf3")
    fig.update_yaxes(gridcolor="#edf1f5", zerolinecolor="#dce4ec")
    return fig


def render_overview() -> None:
    page_heading("Your money, in focus.", "A clear view of your finances, all in one place.")
    today_month = date.today().strftime("%Y-%m")
    month_summary = summary_for_month(frame, today_month)
    all_summary = all_time_summary(frame)
    columns = st.columns(4)
    cards = [
        ("Total income", format_inr(all_summary["income"]), "All recorded income"),
        ("Total expenses", format_inr(all_summary["expenses"]), "All recorded expenses"),
        ("Monthly savings", format_inr(month_summary["savings"]), date.today().strftime("%B %Y")),
        ("Current balance", format_inr(all_summary["balance"]), "Net recorded cash flow"),
    ]
    for column, (label, value, note) in zip(columns, cards):
        with column:
            metric_card(label, value, note)

    st.write("")
    chart_col, category_col = st.columns([1.55, 1])
    with chart_col:
        st.markdown('<div class="section-title">Monthly cash flow</div>', unsafe_allow_html=True)
        trend = monthly_cashflow(frame).tail(8)
        if trend.empty:
            st.info("Add transactions to see your monthly cash-flow chart.")
        else:
            chart_data = trend.melt(
                id_vars="month",
                value_vars=["Income", "Expenses"],
                var_name="Type",
                value_name="Amount",
            )
            fig = px.bar(
                chart_data,
                x="month",
                y="Amount",
                color="Type",
                barmode="group",
                color_discrete_map={"Income": "#16a085", "Expenses": "#f28c6b"},
                labels={"month": "Month", "Amount": "Amount (₹)"},
            )
            st.plotly_chart(chart_layout(fig), width="stretch")
    with category_col:
        st.markdown('<div class="section-title">Where it goes</div>', unsafe_allow_html=True)
        categories = category_spending(frame).head(6)
        if categories.empty:
            st.info("Expense categories will appear here.")
        else:
            fig = px.pie(
                categories,
                values="spending",
                names="category",
                hole=0.66,
                color_discrete_sequence=[
                    "#16a085", "#49bfa7", "#74cdb9", "#f4b183", "#f28c6b", "#9aa9be"
                ],
            )
            fig.update_traces(textposition="inside", textinfo="percent")
            st.plotly_chart(chart_layout(fig, 330), width="stretch")

    st.markdown('<div class="section-title">Latest activity</div>', unsafe_allow_html=True)
    if frame.empty:
        st.info("No transactions have been recorded yet.")
    else:
        latest = frame.head(5).copy()
        latest["date"] = latest["date"].dt.strftime("%d %b %Y")
        latest["amount"] = latest["amount"].map(format_inr)
        latest = latest.rename(
            columns={
                "date": "Date",
                "type": "Type",
                "category": "Category",
                "description": "Description",
                "amount": "Amount",
            }
        )
        st.dataframe(
            latest[["Date", "Type", "Category", "Description", "Amount"]],
            width="stretch",
            hide_index=True,
        )


def category_options(transaction_type: str) -> list[str]:
    """Return categories compatible with a transaction type."""
    if transaction_type == "Income":
        return ["Salary", "Freelance", "Investment", "Gift", "Other Income"]
    return [
        "Rent", "Groceries", "Transport", "Dining", "Utilities", "Healthcare",
        "Shopping", "Entertainment", "Education", "Travel", "Subscriptions",
        "Other Expense",
    ]


def render_add_transaction() -> None:
    st.markdown('<div class="section-title">Add a transaction</div>', unsafe_allow_html=True)
    transaction_type = st.selectbox("Type", ["Expense", "Income"], key="add_type")
    description = st.text_input(
        "Description",
        placeholder="e.g. Monthly grocery shopping at the market",
        key="add_description",
    )
    prediction = None
    if description.strip():
        try:
            prediction = predict_category(description)
            st.caption(
                f"AI suggestion: **{prediction['category']}** "
                f"({prediction['confidence']:.0%} model confidence). "
                f"{prediction['explanation']}"
            )
        except ValueError as error:
            st.warning(str(error))
    category_list = category_options(transaction_type)
    suggested_category = prediction["category"] if prediction else ""
    default_index = (
        category_list.index(suggested_category)
        if suggested_category in category_list
        else 0
    )
    category_key = f"add_category_{transaction_type}_{suggested_category or 'default'}"
    category = st.selectbox(
        "Category",
        category_list,
        index=default_index,
        key=category_key,
    )
    with st.form("add_transaction_form", clear_on_submit=True):
        transaction_date = st.date_input("Date", value=date.today())
        amount = st.number_input("Amount (₹)", min_value=1.0, value=500.0, step=100.0)
        submitted = st.form_submit_button("Save transaction", type="primary")
        if submitted:
            try:
                database.add_transaction(
                    transaction_date.isoformat(),
                    transaction_type,
                    category,
                    description,
                    amount,
                )
            except (ValueError, OSError) as error:
                st.error(f"Could not save this transaction: {error}")
            else:
                st.success("Transaction saved.")
                st.rerun()


def render_transaction_management() -> None:
    if frame.empty:
        st.info("There are no transactions to manage.")
        return
    ids = frame["id"].astype(int).tolist()
    selected_id = st.selectbox("Choose a transaction to edit or delete", ids)
    selected = next(row for row in transactions if row["id"] == selected_id)
    with st.form(f"edit_transaction_{selected_id}"):
        columns = st.columns(2)
        types = ["Expense", "Income"]
        selected_type_index = types.index(selected["type"])
        transaction_type = columns[0].selectbox(
            "Type", types, index=selected_type_index, key="edit_type"
        )
        transaction_date = columns[1].date_input(
            "Date", value=date.fromisoformat(selected["date"]), key="edit_date"
        )
        description = st.text_input(
            "Description", value=selected["description"], key="edit_description"
        )
        category_list = category_options(transaction_type)
        selected_category = selected["category"]
        if selected_category not in category_list:
            selected_category = category_list[0]
        category = st.selectbox(
            "Category",
            category_list,
            index=category_list.index(selected_category),
            key="edit_category",
        )
        amount = st.number_input(
            "Amount (₹)",
            min_value=1.0,
            value=float(selected["amount"]),
            step=100.0,
            key="edit_amount",
        )
        updated = st.form_submit_button("Save changes", type="primary")
        if updated:
            try:
                database.update_transaction(
                    int(selected_id),
                    transaction_date.isoformat(),
                    transaction_type,
                    category,
                    description,
                    amount,
                )
            except (ValueError, OSError) as error:
                st.error(f"Could not update this transaction: {error}")
            else:
                st.success("Changes saved.")
                st.rerun()
    if st.button("Delete selected transaction", type="secondary"):
        if database.delete_transaction(int(selected_id)):
            st.success("Transaction deleted.")
            st.rerun()
        else:
            st.error("This transaction was not found. Refresh and try again.")


def render_transactions() -> None:
    page_heading("Transactions", "Add, find, and manage your income and expenses.")
    add_tab, manage_tab, history_tab = st.tabs(
        ["＋ Add transaction", "✎ Edit or delete", "⌕ Search & filter"]
    )
    with add_tab:
        render_add_transaction()
    with manage_tab:
        render_transaction_management()
    with history_tab:
        search_col, type_col, category_col = st.columns([2, 1, 1])
        search = search_col.text_input(
            "Search description or category", placeholder="Try 'groceries'"
        )
        selected_type = type_col.selectbox(
            "Type", ["All", "Income", "Expense"], key="filter_type"
        )
        categories = ["All"] + sorted(frame["category"].dropna().unique().tolist())
        selected_category = category_col.selectbox(
            "Category", categories, key="filter_category"
        )
        filtered = frame.copy()
        if search.strip():
            match = filtered["description"].str.contains(
                search.strip(), case=False, na=False, regex=False
            ) | filtered["category"].str.contains(
                search.strip(), case=False, na=False, regex=False
            )
            filtered = filtered.loc[match]
        if selected_type != "All":
            filtered = filtered.loc[filtered["type"] == selected_type]
        if selected_category != "All":
            filtered = filtered.loc[filtered["category"] == selected_category]
        show_frame = filtered.copy()
        if not show_frame.empty:
            show_frame["date"] = show_frame["date"].dt.strftime("%d %b %Y")
            show_frame["amount"] = show_frame["amount"].map(format_inr)
        st.caption(f"{len(filtered)} transaction(s) found")
        st.dataframe(
            show_frame.rename(
                columns={
                    "date": "Date",
                    "type": "Type",
                    "category": "Category",
                    "description": "Description",
                    "amount": "Amount",
                }
            )[["Date", "Type", "Category", "Description", "Amount"]],
            width="stretch",
            hide_index=True,
        )


def render_reports() -> None:
    page_heading("Monthly reports", "Explore your cash flow and category-level spending.")
    if not available_months(frame):
        st.info("Add transactions to generate a report.")
        return
    months = available_months(frame)
    month = st.selectbox("Report month", months)
    summary = summary_for_month(frame, month)
    columns = st.columns(4)
    report_cards = [
        ("Income", format_inr(summary["income"])),
        ("Expenses", format_inr(summary["expenses"])),
        ("Net savings", format_inr(summary["savings"])),
        ("Savings rate", f"{summary['savings_rate']:.0%}"),
    ]
    for column, (label, value) in zip(columns, report_cards):
        with column:
            metric_card(label, value, month)
    st.write("")
    flow_col, category_col = st.columns([1.25, 1])
    with flow_col:
        st.markdown('<div class="section-title">Income and expenses over time</div>', unsafe_allow_html=True)
        trend = monthly_cashflow(frame)
        if trend.empty:
            st.info("No transaction history yet.")
        else:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=trend["month"], y=trend["Income"], name="Income",
                    mode="lines+markers", line=dict(color="#16a085", width=3),
                    fill="tozeroy", fillcolor="rgba(22,160,133,.08)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=trend["month"], y=trend["Expenses"], name="Expenses",
                    mode="lines+markers", line=dict(color="#f28c6b", width=3),
                )
            )
            st.plotly_chart(chart_layout(fig, 360), width="stretch")
    with category_col:
        st.markdown('<div class="section-title">Selected month by category</div>', unsafe_allow_html=True)
        selected_expenses = frame.loc[
            (frame["type"] == "Expense")
            & (frame["date"].dt.strftime("%Y-%m") == month)
        ]
        categories = category_spending(selected_expenses)
        if categories.empty:
            st.info("No expenses in this month.")
        else:
            fig = px.bar(
                categories.sort_values("spending"),
                x="spending",
                y="category",
                orientation="h",
                color="spending",
                color_continuous_scale=["#bde9de", "#16a085"],
                labels={"spending": "Amount (₹)", "category": ""},
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(chart_layout(fig, 360), width="stretch")


def render_recommendations() -> None:
    page_heading(
        "Smarter saving starts here.",
        "Practical tips calculated from your recorded spending—not generic guesses.",
    )
    recommendations = spending_recommendations(frame)
    if not recommendations:
        st.info("Add expense transactions to get recommendations based on your data.")
        return
    st.caption(
        "These tips use simple, transparent rules on your latest three months of "
        "recorded transactions. They are educational guidance, not financial advice."
    )
    for recommendation in recommendations:
        st.markdown(
            f'<div class="tip-card"><div class="tip-title">{recommendation["title"]}</div>'
            f'<div class="tip-detail">{recommendation["detail"]}</div></div>',
            unsafe_allow_html=True,
        )


inject_styles()
with st.sidebar:
    st.markdown('<div class="brand">Fin<span>AI</span></div>', unsafe_allow_html=True)
    st.caption("PERSONAL FINANCE, MADE CLEAR")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Overview", "Transactions", "Monthly reports", "Recommendations"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("LOCAL DEMO · INR")
    st.caption(f"{len(frame)} transactions stored")
    st.caption("Your records stay in a local SQLite database.")

if page == "Overview":
    render_overview()
elif page == "Transactions":
    render_transactions()
elif page == "Monthly reports":
    render_reports()
else:
    render_recommendations()
