"""TelcoGuard - Customer Leaving Alert dashboard (Streamlit)."""
from __future__ import annotations

import base64
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import model
import preprocessing as prep

BASE = Path(__file__).parent
DATA_FILE = BASE / "data" / "Customer_Churn_Cleaned.csv"
SAMPLE_FILE = BASE / "data" / "sample_customers.csv"

RISK_COLOURS = {"High": "#dc2626", "Medium": "#eab308", "Low": "#16a34a"}
CHURN_COLOURS = {"Yes": "#1f4d36", "No": "#9cc5a1", "Unlabelled": "#9ca3af"}
MAX_TABLE_ROWS = 5_000      # rows drawn on screen; downloads keep every row
MAX_CHART_ROWS = 50_000     # larger data is sampled for point-based charts
MAX_FILE_MB = 200           # beyond this an ordinary PC is likely to run out of memory

HEADINGS = {
    "overview": "A snapshot of your customers and past churn",
    "cleaning": "What was checked, changed and removed",
    "analytics": "Search, filter and export customer records",
    "prediction": "Estimate churn likelihood for one customer",
    "alerts": "Customers ranked by estimated risk of leaving",
    "performance": "How well the model did on unseen customers",
}

st.set_page_config(page_title="TelcoGuard", page_icon=str(BASE / "assets" / "logo.png"),
                   layout="wide")


# ---------------------------------------------------------------- helpers
def load_css() -> None:
    css = BASE / "assets" / "style.css"
    if css.exists():
        st.html(f"<style>{css.read_text(encoding='utf-8')}</style>")


@st.cache_data(show_spinner="Cleaning data...", max_entries=5)
def prepare(content: bytes) -> prep.CleanResult:
    return prep.clean_data(prep.read_csv_bytes(content))


@st.cache_resource(show_spinner="Preparing model...", max_entries=5)
def get_model(fingerprint: str, _df: pd.DataFrame, version: int,
              save: bool) -> tuple[dict, str]:
    """Reuse the saved model for unchanged data, otherwise train a new one."""
    if version == 0:
        saved = model.load_model(fingerprint)
        if saved:
            return saved, ""
    bundle = model.train_model(_df)
    warning = ""
    if save:
        try:
            model.save_model(bundle)
        except OSError as exc:
            warning = f"The model works, but could not be saved: {exc}"
    return bundle, warning


def kpis(items: list[tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="kpi" style="--accent:{colour}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div></div>' for label, value, colour in items)
    st.html(f'<div class="kpi-grid">{cards}</div>')


def show(fig: go.Figure, height: int = 340) -> None:
    fig.update_layout(template="plotly_white", height=height,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20, r=20, t=55, b=20), legend_title_text="")
    st.plotly_chart(fig, width="stretch", theme=None)


def table(df: pd.DataFrame, **kwargs) -> None:
    if len(df) > MAX_TABLE_ROWS:
        st.caption(f"Showing the first {MAX_TABLE_ROWS:,} of {len(df):,} rows. "
                   "Downloads include all matching rows.")
    st.dataframe(df.head(MAX_TABLE_ROWS), width="stretch", hide_index=True, **kwargs)


def percent(p: float) -> str:
    # Round down so that 69.96% is never shown as 70.0% beside "Medium".
    return f"{math.floor(p * 1000 + 1e-9) / 10:.1f}%"


def labels(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Contract"] = out["Contract"].fillna("Unknown")
    out["Churn"] = out["Churn"].fillna("Unlabelled")
    return out


def scored(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    out = labels(df)
    probability = model.predict_probability(bundle, df)
    out["Churn probability"] = probability
    out["Predicted status"] = np.where(probability >= 0.5, "May leave", "Likely to stay")
    out["Risk"] = [model.risk_level(p) for p in probability]
    return out.rename(columns={"Churn": "Actual churn"})


ESTIMATE_NOTE = (
    "These are **estimated churn likelihoods** based on patterns in your data. The CSV "
    "has no dated monthly snapshots, so next-month predictions have **not been "
    "independently validated** and no outcome is guaranteed.")


def check_labels(df: pd.DataFrame) -> None:
    """Warn when the churn pattern suggests Yes and No have been swapped."""
    known = df[df["Churn"].isin(["Yes", "No"])]
    groups = (known["Churn"] == "Yes").groupby(known["Contract"]).agg(["mean", "size"])
    if not {"Month-to-month", "Two year"} <= set(groups.index):
        return
    short, long = groups.loc["Month-to-month"], groups.loc["Two year"]
    if min(short["size"], long["size"]) >= 30 and long["mean"] > short["mean"]:
        st.warning(
            f"**Check your Churn labels.** {long['mean']:.0%} of two-year customers are "
            f"marked as churned, against {short['mean']:.0%} of month-to-month customers. "
            "This is usually the other way round, so Yes and No may be swapped. "
            "If they are, every prediction and alert here is reversed.")


# ---------------------------------------------------------------- pages
def page_overview(result: prep.CleanResult) -> None:
    df = labels(result.cleaned)
    known = df[df["Churn"].isin(["Yes", "No"])]
    left = int((known["Churn"] == "Yes").sum())
    rate = f"{left / len(known):.1%}" if len(known) else "n/a"
    charge, tenure = df["MonthlyCharges"].mean(), df["tenure"].mean()
    kpis([("Total customers", f"{len(df):,}", "#1f4d36"),
          ("Actual churned", f"{left:,}", "#3f7d58"),
          ("Actual stayed", f"{len(known) - left:,}", "#7fae88"),
          ("Historical churn rate", rate, "#3f7d58"),
          ("Avg monthly charges", "n/a" if pd.isna(charge) else f"{charge:,.2f}", "#1f4d36"),
          ("Avg tenure (months)", "n/a" if pd.isna(tenure) else f"{tenure:.1f}", "#7fae88")])
    plot = df
    if len(df) > MAX_CHART_ROWS:
        plot = df.sample(MAX_CHART_ROWS, random_state=1)
        st.caption(f"The histogram and box plot use a sample of {MAX_CHART_ROWS:,} customers.")

    a, b = st.columns(2)
    with a:
        show(px.pie(df.groupby("Churn").size().reset_index(name="Customers"),
                    names="Churn", values="Customers", hole=.6, color="Churn",
                    color_discrete_map=CHURN_COLOURS, title="Churn distribution"))
    with b:
        counts = df["Contract"].value_counts().reset_index()
        show(px.bar(counts, x="Contract", y="count", color="Contract",
                    title="Contract distribution",
                    color_discrete_sequence=["#1f4d36", "#3f7d58", "#7fae88", "#94a3b8"]))
    grouped = df.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
    show(px.bar(grouped, x="Contract", y="Customers", color="Churn", barmode="group",
                color_discrete_map=CHURN_COLOURS, title="Churn by contract type"))
    a, b = st.columns(2)
    with a:
        show(px.histogram(plot, x="tenure", color="Churn", nbins=30,
                          color_discrete_map=CHURN_COLOURS,
                          title="Tenure distribution (months)"))
    with b:
        show(px.box(plot, x="Churn", y="MonthlyCharges", color="Churn",
                    color_discrete_map=CHURN_COLOURS,
                    title="Monthly charges by churn status"))


def page_cleaning(result: prep.CleanResult) -> None:
    raw, cleaned = result.raw, result.cleaned
    kpis([("Rows uploaded", f"{len(raw):,}", "#1f4d36"),
          ("Columns", f"{raw.shape[1]}", "#7fae88"),
          ("Rows after cleaning", f"{len(cleaned):,}", "#3f7d58"),
          ("Records corrected", f"{result.records_changed:,}", "#eab308"),
          ("Records removed", f"{len(result.removed):,}", "#dc2626")])
    for note in result.notes:
        st.info(note)

    st.subheader("Before and after")
    st.dataframe(result.stats, width="stretch")
    st.subheader("Cleaning summary: what changed and why")
    if result.log.empty:
        st.success("No problems found. Nothing was changed or removed.")
    else:
        table(result.log)
    if not result.removed.empty:
        with st.expander(f"Removed records ({len(result.removed)})", expanded=True):
            table(result.removed)
            st.download_button("Download removed records", prep.to_safe_csv(result.removed),
                               "removed_records.csv", "text/csv")

    preview, missing, types, bad = st.tabs(
        ["Uploaded preview", "Missing values", "Data types", "Invalid values"])
    with preview:
        table(raw.head(100))
    with missing:
        table(pd.DataFrame({"Column": cleaned.columns,
                            "Missing after cleaning": cleaned.isna().sum().values}))
    with types:
        table(pd.DataFrame({
            "Column": cleaned.columns,
            "Uploaded as": ["text"] * len(cleaned.columns),
            "Cleaned type": [str(t) for t in cleaned.dtypes]}))
    with bad:
        if result.invalid.empty:
            st.success("No invalid values.")
        else:
            table(result.invalid)
    st.download_button("⬇️ Download cleaned CSV", prep.to_safe_csv(cleaned),
                       "Customer_Churn_Cleaned_output.csv", "text/csv", type="primary")


def page_analytics(result: prep.CleanResult) -> None:
    df = labels(result.cleaned)
    a, b, c = st.columns(3)
    search = a.text_input("Search customerID").strip()
    contracts = b.multiselect("Contract", sorted(df["Contract"].unique()))
    churn = c.multiselect("Actual churn", sorted(df["Churn"].unique()))
    a, b = st.columns(2)
    sort_by = a.selectbox("Sort by", ["Original order", "tenure", "MonthlyCharges"])
    order = b.radio("Order", ["Ascending", "Descending"], horizontal=True)

    if search:
        df = df[df["customerID"].str.contains(search, case=False, regex=False)]
    if contracts:
        df = df[df["Contract"].isin(contracts)]
    if churn:
        df = df[df["Churn"].isin(churn)]
    if sort_by != "Original order":
        df = df.sort_values(sort_by, ascending=order == "Ascending")

    st.caption(f"{len(df):,} matching records")
    if df.empty:
        st.info("No customers match these filters.")
        return
    table(df, height=480)
    st.download_button("⬇️ Download filtered records", prep.to_safe_csv(df),
                       "filtered_customers.csv", "text/csv")


def prediction_card(probability: float) -> None:
    risk = model.risk_level(probability)
    status = "May leave (Yes)" if probability >= 0.5 else "Likely to stay (No)"
    st.html(f'<div class="result" style="--accent:{RISK_COLOURS[risk]}">'
            f'<h3>{risk} risk · {status}</h3>'
            f'<p>Estimated probability of leaving: <b>{percent(probability)}</b></p>'
            f'<p>Estimated probability of staying: <b>{100 - float(percent(probability)[:-1]):.1f}%</b></p></div>')
    st.progress(float(probability))


def page_prediction(result: prep.CleanResult, bundle: dict) -> None:
    st.info(ESTIMATE_NOTE)
    df = result.cleaned
    existing, manual = st.tabs(["Existing customer", "New customer"])
    with existing:
        ids = df["customerID"]
        if len(df) > MAX_TABLE_ROWS:
            query = st.text_input("Search customerID (part of the ID is enough)").strip()
            if query:
                ids = ids[ids.str.contains(query, case=False, regex=False)]
            if ids.empty:
                st.info("No customer ID matches. Showing the first records instead.")
                ids = df["customerID"]
        chosen = st.selectbox("Select a customer (type to search)", ids.head(MAX_TABLE_ROWS))
        row = df[df["customerID"] == chosen].head(1)
        record = row.iloc[0]
        kpis([("Customer ID", html.escape(str(record["customerID"])), "#1f4d36"),
              ("Contract", "Unknown" if pd.isna(record["Contract"]) else record["Contract"], "#3f7d58"),
              ("Tenure", "Missing" if pd.isna(record["tenure"]) else f"{record['tenure']:g} month{'' if record['tenure'] == 1 else 's'}", "#7fae88"),
              ("Monthly charges", "Missing" if pd.isna(record["MonthlyCharges"]) else f"{record['MonthlyCharges']:,.2f}", "#1f4d36")])
        if row[model.FEATURES].isna().any(axis=None):
            st.warning("Some values are missing, so typical training values are used. "
                       "Treat this estimate with extra caution.")
        prediction_card(float(model.predict_probability(bundle, row)[0]))
        actual = "Unlabelled" if pd.isna(record["Churn"]) else record["Churn"]
        st.caption(f"Actual historical churn label in the CSV: **{actual}** "
                   "(shown for comparison, not used as an input).")
    with manual:
        with st.form("manual"):
            a, b, c = st.columns(3)
            contract = a.selectbox("Contract type", prep.CONTRACTS)
            tenure = b.number_input("Tenure (months)", 0, 600, 12)
            monthly = c.number_input("Monthly charges", 0.0, 100000.0, 70.0, step=5.0)
            submitted = st.form_submit_button("Predict", type="primary")
        if submitted:
            model.validate_input(contract, tenure, monthly)
            row = pd.DataFrame([{"Contract": contract, "tenure": tenure,
                                 "MonthlyCharges": monthly}])
            if (tenure > df["tenure"].max() or monthly > df["MonthlyCharges"].max()
                    or monthly < df["MonthlyCharges"].min()):
                st.warning("These values are outside the range in your data, "
                           "so the estimate is less reliable.")
            prediction_card(float(model.predict_probability(bundle, row)[0]))


def page_alerts(result: prep.CleanResult, bundle: dict) -> None:
    st.info(ESTIMATE_NOTE)
    st.caption("**Actual churn** is what the CSV records. **Predicted status** and "
               "**Risk** come from the model. Rows used in training score more "
               "favourably than brand-new customers would.")
    data = scored(result.cleaned, bundle)
    if st.toggle("Only customers who have not already left", value=True):
        data = data[data["Actual churn"] != "Yes"]
    data = data.sort_values("Churn probability", ascending=False)
    counts = data["Risk"].value_counts()
    kpis([(f"{level} risk ({span})", f"{counts.get(level, 0):,}", RISK_COLOURS[level])
          for level, span in (("High", "70-100%"), ("Medium", "40-69%"), ("Low", "0-39%"))])

    columns = ["customerID", "Contract", "tenure", "MonthlyCharges",
               "Churn probability", "Predicted status", "Actual churn"]
    for tab, level, icon in zip(st.tabs(["🔴 High", "🟡 Medium", "🟢 Low"]),
                                RISK_COLOURS, ["🔴", "🟡", "🟢"]):
        with tab:
            subset = data[data["Risk"] == level]
            if subset.empty:
                st.info(f"No {level.lower()}-risk customers in this view.")
                continue
            view = subset[columns].copy()
            view["Churn probability"] = [percent(p) for p in view["Churn probability"]]
            table(view)
            if level == "High":
                export = subset[[*columns, "Risk"]].round({"Churn probability": 4})
                st.download_button(f"{icon} Export high-risk customers",
                                   prep.to_safe_csv(export),
                                   "high_risk_customers.csv", "text/csv")


def page_performance(bundle: dict) -> None:
    m = bundle["metrics"]
    st.caption(f"Trained {bundle['trained_at']} on {bundle['train_rows']:,} customers, "
               f"tested on {bundle['test_rows']:,} unseen customers (80:20 stratified). "
               "Decision threshold: 50%.")
    kpis([("Accuracy", f"{m['accuracy']:.1%}", "#1f4d36"),
          ("Precision", f"{m['precision']:.1%}", "#3f7d58"),
          ("Recall", f"{m['recall']:.1%}", "#7fae88"),
          ("F1-score", f"{m['f1']:.1%}", "#3f7d58"),
          ("ROC-AUC", f"{m['roc_auc']:.3f}", "#1f4d36")])

    a, b = st.columns(2)
    with a:
        names = ["No (stayed)", "Yes (left)"]
        fig = px.imshow(bundle["confusion"], x=names, y=names, text_auto=True,
                        color_continuous_scale="Greens", title="Confusion matrix",
                        labels=dict(x="Predicted", y="Actual", color="Customers"))
        show(fig, 400)
    with b:
        fpr, tpr = bundle["roc"]
        fig = go.Figure([
            go.Scatter(x=fpr, y=tpr, name="Model", line=dict(color="#7fae88", width=3)),
            go.Scatter(x=[0, 1], y=[0, 1], name="Random guess",
                       line=dict(color="#94a3b8", dash="dash"))])
        fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                          yaxis_title="True positive rate")
        show(fig, 400)

    st.subheader("Classification report")
    st.dataframe(bundle["report"].round(3), width="stretch")

    (tn, fp), (fn, tp) = bundle["confusion"]
    st.subheader("In simple words")
    st.markdown(f"""
- **Accuracy:** {m['accuracy']:.0%} of test customers were classified correctly. Always guessing the
  more common answer would score {m['baseline_accuracy']:.0%}, so compare against that.
- **Precision:** when the model says "may leave", it is right {m['precision']:.0%} of the time
  ({tp} correct, {fp} false alarms).
- **Recall:** it caught {tp} of the {tp + fn} customers who actually left and missed {fn}.
  Including medium-risk (40% and above) catches {m['recall_at_alert']:.0%}.
- **F1-score:** one number balancing precision and recall ({m['f1']:.2f}).
- **ROC-AUC:** {m['roc_auc']:.2f} is the chance that a customer who left is ranked riskier than one
  who stayed. 0.5 is guessing and 1.0 is perfect.
""")
    st.info(ESTIMATE_NOTE)


# ---------------------------------------------------------------- app
PAGES = {
    ":material/dashboard: Overview": "overview",
    ":material/cleaning_services: Data Cleaning": "cleaning",
    ":material/groups: Customer Analytics": "analytics",
    ":material/person_search: Customer Prediction": "prediction",
    ":material/notifications_active: Leaving Alerts": "alerts",
    ":material/monitoring: Model Performance": "performance",
}


def choose_data() -> tuple[bytes | None, str]:
    """Sidebar data controls. Returns (file content, source name)."""
    state = st.session_state
    st.markdown("**Data source**")
    upload = st.file_uploader("Upload or replace CSV", type="csv")
    if upload is not None and upload.size > MAX_FILE_MB * 1024 ** 2:
        st.error(f"This file is {upload.size / 1024 ** 2:,.0f} MB. The app can reliably "
                 f"process up to about {MAX_FILE_MB} MB, because the whole file is held "
                 "in memory. Upload a smaller extract.")
    elif upload is not None:
        content = upload.getvalue()
        if st.button("Save as project dataset", width="stretch",
                     help="Keeps it for next time. The old file is backed up."):
            try:
                prepare(content)  # never overwrite good data with a bad file
                DATA_FILE.parent.mkdir(exist_ok=True)
                if DATA_FILE.exists():
                    DATA_FILE.with_suffix(".backup.csv").write_bytes(DATA_FILE.read_bytes())
                DATA_FILE.write_bytes(content)
                st.success("Saved.")
            except (prep.DataError, OSError) as exc:
                st.error(f"Not saved: {exc}")
        return content, upload.name
    if state.get("use_sample") and SAMPLE_FILE.exists():
        if st.button("Stop using sample data", width="stretch"):
            state.use_sample = False
            st.rerun()
        return SAMPLE_FILE.read_bytes(), "sample"
    if DATA_FILE.exists():
        return DATA_FILE.read_bytes(), DATA_FILE.name
    return None, ""


def main() -> None:
    load_css()
    with st.sidebar:
        logo = base64.b64encode((BASE / "assets" / "logo.svg").read_bytes()).decode()
        st.html(f'<div class="brandrow"><img src="data:image/svg+xml;base64,{logo}" '
                'alt="TelcoGuard logo"><div class="brand">Telco<span>Guard</span></div></div>'
                '<div class="subtitle">AI-Powered Customer Retention &amp; Churn Prediction System</div>')
        choice = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.html('<hr class="rule">')
        content, source = choose_data()
        if SAMPLE_FILE.exists():
            st.download_button("Download sample dataset", SAMPLE_FILE.read_bytes(),
                               "sample_customers.csv", "text/csv", width="stretch")

    page = PAGES[choice]
    title = choice.split(": ", 1)[1]
    st.html(f'<div class="hero"><h1>{title}</h1><p>{HEADINGS[page]}</p></div>')

    if content is None:
        st.warning("No dataset found. Upload a CSV in the sidebar, or place "
                   "`Customer_Churn_Cleaned.csv` in the `data` folder.")
        st.markdown("Required columns: " + ", ".join(f"`{c}`" for c in prep.REQUIRED_COLUMNS))
        if SAMPLE_FILE.exists() and st.button("Explore with made-up sample data"):
            st.session_state.use_sample = True
            st.rerun()
        return
    if source == "sample":
        st.warning("**Demo mode:** these customers are made up. Results say nothing "
                   "about your real customers.")

    try:
        result = prepare(content)
    except prep.DataError as exc:
        st.error(str(exc))
        return
    check_labels(result.cleaned)

    if page == "overview":
        page_overview(result)
    elif page == "cleaning":
        page_cleaning(result)
    elif page == "analytics":
        page_analytics(result)
    else:
        try:
            if st.sidebar.button("Retrain model", width="stretch"):
                st.session_state.version = st.session_state.get("version", 0) + 1
            bundle, warning = get_model(
                model.data_fingerprint(result.cleaned), result.cleaned,
                st.session_state.get("version", 0), source != "sample")
            if warning:
                st.sidebar.warning(warning)
            if page == "prediction":
                page_prediction(result, bundle)
            elif page == "alerts":
                page_alerts(result, bundle)
            else:
                page_performance(bundle)
        except model.ModelError as exc:
            st.error(str(exc))


try:
    main()
except Exception as exc:  # last safety net: show a message, not a crash
    st.error("Something went wrong on this page.")
    st.exception(exc)
