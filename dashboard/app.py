"""Run with python -m streamlit run dashboard/app.py from the repository root."""

import pandas as pd
import streamlit as st
import plotly.express as px
from retainiq.analytics import campaign, LEVELS, ACTIONS
from retainiq.data import CAT, FIELDS, NUM
from retainiq.service import predict, batch, overview
from retainiq.registry import read, release

st.set_page_config(page_title="RetainIQ • Retention analytics", layout="wide")
st.markdown(
    """<style>
[data-testid="stSidebar"]{background:#10283c}
[data-testid="stSidebar"] *{color:#f0f6ff}
[data-testid="stMetric"]{border:1px solid #d2e0e5;border-top:3px solid #0b998a;border-radius:10px;padding:14px}
[data-testid="stMetricValue"]{font-size:1.65rem}
.block-container{padding-top:3.4rem;max-width:1500px}
h1,h2,h3{letter-spacing:-.035em}
</style>""",
    unsafe_allow_html=True,
)


def cards(data):
    for c, (k, v) in zip(st.columns(len(data)), data.items()):
        c.metric(k, v)


def chart(fig, height=335):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, b=15, t=50),
        font_family="Arial",
        colorway=["#09877b", "#3762ac", "#de8731", "#b24658", "#7759ae", "#36869b"],
    )
    st.plotly_chart(fig, width="stretch")


def distribution(frame, k):
    counts = (
        frame[k]
        .value_counts()
        .reindex(LEVELS, fill_value=0)
        .rename_axis("Risk")
        .reset_index(name="Accounts")
    )
    chart(
        px.bar(
            counts,
            x="Risk",
            y="Accounts",
            color="Risk",
            color_discrete_sequence=["#128679", "#4373ab", "#cb711b", "#b33b54"],
            title="Risk distribution",
            text_auto=True,
        ).update_layout(showlegend=False)
    )


def picture(name):
    path = folder / (name + ".png")
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.info(f"No {name} chart for this release. Run the full pipeline.")


def profiles(d: pd.DataFrame) -> pd.DataFrame:
    return (
        d.groupby("segment")
        .agg(
            accounts=("row", "size"),
            avg_bill=("monthlycharges", "mean"),
            tenure=("tenure", "mean"),
            churn=("churn", "mean"),
            charges=("monthlycharges", "sum"),
            exposure=("exposure", "sum"),
        )
        .round(3)
    )


def local(result):
    cards(
        {
            "Churn probability": f"{result['churn_probability']:.1%}",
            "Risk": result["risk_level"],
            "Flagged": "Yes" if result["prediction"] else "No",
            "Model": result["model_version"],
        }
    )
    st.write("Segment", result["segment"])
    st.caption(f"Prediction event {result['event_id']}")
    st.info(result["recommended_action"])
    values = (
        pd.Series(result["contributions"])
        .sort_values()
        .rename_axis("Feature")
        .reset_index(name="Change")
    )
    chart(
        px.bar(
            values,
            x="Change",
            y="Feature",
            orientation="h",
            color=values.Change.gt(0).map({True: "Raises", False: "Lowers or neutral"}),
            color_discrete_map={"Raises": "#bf4852", "Lowers or neutral": "#078377"},
            title=f"SHAP probability contributions from baseline {result['baseline']:.2%}",
        ).update_yaxes(dtick=1),
        height=560,
    )
    st.caption(
        "Approximate associations in the fitted model. Changes to a feature may have no causal effect."
    )


def executive() -> None:
    d = portfolio_data(folder)
    o = overview(d)
    cards(
        {
            "Customers": f"{len(d):,}",
            "Observed churn": f"{d.churn.mean():.1%}",
            "Exposure": f"${d.exposure.sum():,.0f}",
            "High + critical": o["high_or_critical"],
        }
    )
    st.caption(
        f"Monthly charges ${d.monthlycharges.sum():,.0f} · Average tenure {d.tenure.mean():.1f} months"
    )
    a, b = st.columns(2)
    with a:
        distribution(d, "risk")
        chart(
            px.histogram(
                d, x="tenure", color="churn", nbins=12, title="Customers by tenure and outcome"
            )
        )
    with b:
        rates = d.groupby("contract").churn.mean().sort_values(ascending=False).reset_index()
        chart(
            px.bar(
                rates,
                x="contract",
                y="churn",
                title="Observed churn by contract",
                text_auto=".1%",
            ).update_yaxes(tickformat=".0%")
        )
        chart(
            px.line(
                d.assign(year=(d.tenure // 12)).groupby("year").churn.mean().reset_index(),
                x="year",
                y="churn",
                markers=True,
                title="Churn by completed years",
            ).update_yaxes(tickformat=".0%")
        )
    st.write(
        f"Highest observed churn in this sample was {rates.iloc[0].contract} at {rates.iloc[0].churn:.1%}."
    )
    st.dataframe(profiles(d))


def customer_prediction() -> None:
    d = portfolio_data(folder)
    labels = {
        "seniorcitizen": "Senior citizen",
        "tenure": "Tenure (months)",
        "monthlycharges": "Monthly charges ($)",
        "totalcharges": "Total charges ($)",
        "phoneservice": "Phone service",
        "multiplelines": "Multiple lines",
        "internetservice": "Internet service",
        "onlinesecurity": "Online security",
        "onlinebackup": "Online backup",
        "deviceprotection": "Device protection",
        "techsupport": "Technical support",
        "streamingtv": "Streaming TV",
        "streamingmovies": "Streaming movies",
        "paymentmethod": "Payment method",
        "paperlessbilling": "Paperless billing",
    }
    with st.form("account"):
        cols = st.columns(3)
        x = {}
        for i, k in enumerate(FIELDS):
            label = labels.get(k, k.capitalize())
            if k in CAT:
                x[k] = cols[i % 3].selectbox(label, CAT[k])
            elif k == "seniorcitizen":
                x[k] = cols[i % 3].selectbox(
                    label, [0, 1], format_func=lambda value: "Yes" if value else "No"
                )
            else:
                zero = 0 if k in ["tenure", "seniorcitizen"] else 0.0
                x[k] = cols[i % 3].number_input(
                    label, zero, type(zero)(NUM[k]), type(zero)(d[k].median())
                )
        if st.checkbox("Cumulative bill unavailable"):
            x["totalcharges"] = None
        st.caption(
            "If phone or internet is absent, select the corresponding no-service option for every dependent field."
        )
        submitted = st.form_submit_button("Score account", type="primary")
    if submitted:
        with st.spinner("Estimating contributions…"):
            local(predict(pd.DataFrame([x]), True, folder=folder)[0])


def batch_prediction() -> None:
    d = portfolio_data(folder)
    sample = d[FIELDS].head(5).copy()
    sample[["tenure", "seniorcitizen"]] = sample[["tenure", "seniorcitizen"]].astype(int)
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample.csv")
    upload = st.file_uploader("Account records", type="csv")
    if upload and st.button("Validate and score"):
        frame = pd.read_csv(upload)
        if not 1 <= len(frame) <= 5000:
            raise ValueError("Upload 1 to 5000 rows")
        st.session_state["batch"] = folder.name, upload.file_id, batch(frame, folder)
    version, key, output = st.session_state.get("batch", (None, None, None))
    if upload and version == folder.name and key == upload.file_id:
        results, errors = output
        if errors:
            st.warning("Invalid lines excluded")
            st.dataframe(errors)
        if len(results):
            distribution(results, "risk_level")
            levels = st.multiselect("Show risk levels", LEVELS, LEVELS)
            subset = results[results.risk_level.isin(levels)]
            st.dataframe(subset)
            st.download_button("Download filtered scores", subset.to_csv(index=False), "scores.csv")


def performance() -> None:
    scores = read(folder / "test.json")
    st.subheader("Held-out performance")
    st.dataframe(pd.DataFrame(scores).T.drop(columns="auc_interval").astype(float))
    st.write("Bootstrap ROC-AUC interval", scores["calibrated"]["auc_interval"])
    picture("evaluation")
    st.subheader("Development folds")
    st.dataframe(pd.read_csv(folder / "comparison.csv"))
    picture("selection")
    picture("optimization")
    st.dataframe(pd.read_csv(folder / "thresholds.csv"))
    for field in ["segment", "contract", "months"]:
        with st.expander("Errors by " + field):
            st.dataframe(pd.read_csv(folder / f"errors_{field}.csv"))


def explanations() -> None:
    st.caption(
        "Permutation importance measures lost validation AP. SHAP uses 50 validation examples and encoded categories in the summary."
    )
    st.dataframe(pd.read_csv(folder / "importance.csv"))
    for name in ["summary", "waterfall", "dependence", "partial"]:
        picture(name)
    st.write("For an interactive explanation open Customer prediction.")


def segmentation() -> None:
    d = portfolio_data(folder)
    st.dataframe(profiles(d))
    chart(
        px.scatter(
            d,
            x="PC1",
            y="PC2",
            color="segment",
            opacity=0.6,
            title="Behavior projected into two dimensions",
        )
    )
    sweep = pd.read_csv(folder / "clusters.csv")
    chart(px.line(sweep, x="k", y="inertia", markers=True, title="Elbow diagnostic"))
    st.dataframe(sweep)


def strategy() -> None:
    d = portfolio_data(folder)
    st.info(
        "Simulation assumes one billing period, uniform success among would-be churners and a discount paid for every contact. Only positive expected net returns qualify."
    )
    a, b, c = st.columns(3)
    budget = a.number_input("Budget ($)", 0.0, value=500.0)
    contact = b.number_input("Cost per contact ($)", 0.01, value=2.0)
    discount = c.number_input("Discount ($)", 0.0, value=3.0)
    success = a.slider("Assumed success (%)", 0, 100, 25)
    capacity = b.number_input("Contact capacity", 0, len(d), min(100, len(d)))
    chosen, s = campaign(d, budget, contact, discount, success / 100, capacity)
    cards(
        {
            "Contacts": len(chosen),
            "Gross retained": f"${s['retained']:,.2f}",
            "Cost": f"${s['cost']:,.2f}",
            "Net": f"${s['net']:,.2f}",
            "ROI": f"{s['roi']:.1%}" if s["roi"] is not None else "—",
        }
    )
    targets = chosen[["row", "risk", "probability", "segment", "exposure", "retained"]].copy()
    targets["suggestion"] = targets.risk.map(dict(zip(LEVELS, ACTIONS)))
    st.dataframe(targets)
    st.download_button("Download scenario", targets.to_csv(index=False), "outreach.csv")
    st.subheader("Highest churn probabilities")
    st.dataframe(d.nlargest(capacity, "probability")[["row", "probability", "exposure"]])


def monitoring() -> None:
    from retainiq.monitor import status
    from retainiq.database import history

    logs = history(folder.name)
    summary = status(folder, logs)
    st.write("Reference rows", summary["reference"])
    if logs.empty:
        st.info("Score an account to start latency and outcome monitoring.")
    else:
        chart(px.histogram(logs, x="probability", title="Logged scores"))
        st.write("Mean milliseconds per row", summary["mean_ms"])
        st.write(summary["performance"] or "Awaiting outcome labels")
    if not summary["reports"]:
        st.info("Run python -m retainiq.monitor --simulate or supply an observation CSV.")
    for report in summary["reports"]:
        with st.expander(f"{report['source']} · {report['time']} · {report['flagged']} flags"):
            if report.get("quality_error"):
                st.warning(report["quality_error"])
            st.dataframe(report["features"])


@st.cache_data(max_entries=2)
def portfolio_data(folder):
    return pd.read_csv(folder / "portfolio.csv")


views = {
    "Executive dashboard": executive,
    "Customer prediction": customer_prediction,
    "Batch prediction": batch_prediction,
    "Model performance": performance,
    "Explainable AI": explanations,
    "Customer segmentation": segmentation,
    "Retention strategy": strategy,
    "Model monitoring": monitoring,
}
st.sidebar.title("RetainIQ")
st.sidebar.caption("CUSTOMER INTELLIGENCE")
page = st.sidebar.radio("Workspace", list(views), label_visibility="collapsed")
try:
    folder = release()
    selection = read(folder / "selection.json")

except FileNotFoundError:
    st.info(
        "No complete active model. Run the pipeline, register a candidate and promote it as described in README."
    )
    st.stop()
st.sidebar.divider()
st.sidebar.write(f"Model v{folder.name} · {selection['winner']}")
st.sidebar.caption(f"Decision threshold {selection['bands'][1]:.0%}")
st.title(page)
st.caption("Historical holdout • Illustrative monthly exposure • No measured intervention effects")


try:
    views[page]()
except (ValueError, FileNotFoundError) as exc:
    st.error(str(exc))
