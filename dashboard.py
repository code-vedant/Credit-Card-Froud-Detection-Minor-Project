# ============================================================
#  dashboard.py — Interactive Streamlit fraud detection UI
#
#  Usage:  streamlit run dashboard.py
# ============================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os, json
from datetime import datetime

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .stMetric { background: #1e293b; border-radius: 10px; padding: 10px; }
    .risk-low      { color: #22c55e; font-weight: bold; font-size: 1.2rem; }
    .risk-medium   { color: #eab308; font-weight: bold; font-size: 1.2rem; }
    .risk-high     { color: #f97316; font-weight: bold; font-size: 1.2rem; }
    .risk-critical { color: #ef4444; font-weight: bold; font-size: 1.2rem; }
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border-radius: 12px; border: 1px solid #334155;
        padding: 14px; color: white;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=70)
st.sidebar.title("🛡️ Fraud Detection")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["📊 Dashboard", "🔍 Transaction Inspector", "📈 Model Comparison", "⚙️ Batch Scorer"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Configuration**")
model_choice = st.sidebar.selectbox(
    "Active Model",
    ["XGBoost", "LightGBM", "Random Forest", "Logistic Regression", "Neural Network"],
    index=0,
)
threshold = st.sidebar.slider("Decision Threshold", 0.05, 0.95, 0.50, 0.01)
st.sidebar.caption(f"Transactions with score ≥ {threshold:.2f} are flagged as fraud.")


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_or_generate_data(n=10_000):
    """Load/generate a sample dataset for demo."""
    from data_generator import generate_dataset
    from config import DATA_DIR
    path = os.path.join(DATA_DIR, "creditcard.csv")
    if os.path.exists(path):
        return pd.read_csv(path).sample(n=min(n, 50_000), random_state=42)
    return generate_dataset(n_samples=n, save=True)


@st.cache_resource
def get_predictor(model_name):
    try:
        from predictor import FraudPredictor
        return FraudPredictor(model_name=model_name)
    except Exception:
        return None


def get_risk_color(score):
    if score < 0.30: return "#22c55e"
    if score < 0.60: return "#eab308"
    if score < 0.80: return "#f97316"
    return "#ef4444"


def get_risk_label(score):
    if score < 0.30: return "🟢 LOW"
    if score < 0.60: return "🟡 MEDIUM"
    if score < 0.80: return "🟠 HIGH"
    return "🔴 CRITICAL"


# ─────────────────────────────────────────────────────────────
#  PAGE 1 – DASHBOARD
# ─────────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("🛡️ Credit Card Fraud Detection Dashboard")
    st.markdown("Real-time monitoring and analytics for transaction fraud detection.")

    df = load_or_generate_data(50_000)

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    total      = len(df)
    fraud_cnt  = df["Class"].sum()
    legit_cnt  = total - fraud_cnt
    fraud_rate = fraud_cnt / total * 100

    col1.metric("Total Transactions",  f"{total:,}")
    col2.metric("Fraudulent",          f"{int(fraud_cnt):,}", delta=f"{fraud_rate:.3f}%", delta_color="inverse")
    col3.metric("Legitimate",          f"{legit_cnt:,}")
    col4.metric("Fraud Rate",          f"{fraud_rate:.4f}%")

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # Transaction volume over time
    with col_a:
        st.subheader("Transaction Volume Over Time")
        df["hour"] = (df["Time"] // 3600).astype(int) % 48
        hourly = df.groupby(["hour", "Class"]).size().reset_index(name="count")
        hourly["Type"] = hourly["Class"].map({0: "Legitimate", 1: "Fraud"})
        fig = px.line(hourly, x="hour", y="count", color="Type",
                      color_discrete_map={"Legitimate": "#2563eb", "Fraud": "#dc2626"},
                      labels={"hour": "Hour", "count": "Transactions"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # Amount distribution
    with col_b:
        st.subheader("Transaction Amount Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[df["Class"]==0]["Amount"], name="Legitimate",
            marker_color="#2563eb", opacity=0.65, nbinsx=80,
        ))
        fig.add_trace(go.Histogram(
            x=df[df["Class"]==1]["Amount"], name="Fraud",
            marker_color="#dc2626", opacity=0.75, nbinsx=80,
        ))
        fig.update_layout(barmode="overlay",
                          xaxis_title="Amount ($)", yaxis_title="Count",
                          paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    # PCA feature box plots
    st.subheader("PCA Feature Distributions (V1–V10)")
    feat_data = []
    for v in [f"V{i}" for i in range(1, 11)]:
        for cls, lbl in [(0, "Legit"), (1, "Fraud")]:
            subset = df[df["Class"] == cls]

            if len(subset) == 0:
                continue  # safety

            n = min(500, len(subset))  # ✅ FIX

            for val in subset[v].sample(n, random_state=42):
                feat_data.append({
                    "Feature": v,
                    "Value": val,
                    "Class": lbl
                })
    feat_df = pd.DataFrame(feat_data)
    fig = px.box(feat_df, x="Feature", y="Value", color="Class",
                 color_discrete_map={"Legit": "#2563eb", "Fraud": "#dc2626"})
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  PAGE 2 – TRANSACTION INSPECTOR
# ─────────────────────────────────────────────────────────────
elif page == "🔍 Transaction Inspector":
    st.title("🔍 Transaction Inspector")
    st.markdown("Enter transaction features to get a real-time fraud score.")

    with st.form("transaction_form"):
        st.subheader("Transaction Details")
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Amount ($)", min_value=0.01, max_value=50000.0,
                                     value=150.00, step=0.01)
            time_s = st.number_input("Time (seconds since first tx)", min_value=0,
                                     max_value=172800, value=43200)
        with col2:
            st.markdown("**PCA Features (V1–V28)**")
            st.caption("Leave at 0.0 for a typical legitimate transaction.")

        st.markdown("**PCA Components**")
        vcols = st.columns(7)
        v_vals = {}
        for i in range(1, 29):
            col_idx = (i - 1) % 7
            v_vals[f"V{i}"] = vcols[col_idx].number_input(
                f"V{i}", value=0.0, step=0.1, format="%.2f",
                key=f"v{i}",
            )

        submitted = st.form_submit_button("🔍 Analyse Transaction", type="primary")

    if submitted:
        transaction = {"Time": time_s, "Amount": amount, **v_vals}

        predictor = get_predictor(model_choice)
        if predictor is None:
            st.warning("⚠️ No trained model found. Run `python main.py` first.")
            score = np.random.uniform(0, 1)  # demo fallback
        else:
            result = predictor.predict(transaction, verbose=False)
            score  = result["score"]

        # Score gauge
        color = get_risk_color(score)
        label = get_risk_label(score)

        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=score * 100,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Fraud Probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": color},
                "steps": [
                    {"range": [0,  30], "color": "#dcfce7"},
                    {"range": [30, 60], "color": "#fef9c3"},
                    {"range": [60, 80], "color": "#ffedd5"},
                    {"range": [80,100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100,
                },
            },
        ))
        fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"### Risk Assessment: {label}")
        st.markdown(f"**Score:** `{score:.4f}` | **Threshold:** `{threshold:.2f}`")
        pred = "⚠️ FRAUD" if score >= threshold else "✅ LEGITIMATE"
        st.markdown(f"**Decision:** {pred}")


# ─────────────────────────────────────────────────────────────
#  PAGE 3 – MODEL COMPARISON
# ─────────────────────────────────────────────────────────────
elif page == "📈 Model Comparison":
    st.title("📈 Model Performance Comparison")

    report_path = os.path.join("reports", "metrics_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            metrics = json.load(f)
        df = pd.DataFrame(metrics)

        # Metrics table
        st.subheader("Metrics Summary")
        display_cols = ["model","f1","roc_auc","pr_auc","precision","recall","mcc"]
        st.dataframe(
            df[display_cols].sort_values("pr_auc", ascending=False)
              .style.format({c: "{:.4f}" for c in display_cols[1:]})
              .highlight_max(subset=display_cols[1:], color="#d1fae5"),
            use_container_width=True,
        )

        # Radar chart
        st.subheader("Model Radar Chart")
        cats = ["f1","roc_auc","pr_auc","precision","recall"]
        fig = go.Figure()
        colors = ["#2563eb","#dc2626","#16a34a","#d97706","#7c3aed","#0891b2"]
        for row, color in zip(df.itertuples(), colors):
            vals = [getattr(row, c) for c in cats]
            fig.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=cats + [cats[0]],
                fill="toself", name=row.model,
                line=dict(color=color), opacity=0.6,
            ))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0,1])),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("No metrics report found. Run `python main.py` to train models first.")

        # Show demo data
        st.subheader("Example metrics (demo)")
        demo = pd.DataFrame({
            "model"    : ["XGBoost","LightGBM","Random Forest","Neural Network","Logistic Regression"],
            "f1"       : [0.921, 0.918, 0.903, 0.885, 0.841],
            "roc_auc"  : [0.987, 0.985, 0.972, 0.961, 0.942],
            "pr_auc"   : [0.843, 0.836, 0.811, 0.789, 0.742],
            "precision": [0.934, 0.929, 0.917, 0.901, 0.873],
            "recall"   : [0.909, 0.907, 0.889, 0.870, 0.811],
        })
        st.dataframe(demo, use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  PAGE 4 – BATCH SCORER
# ─────────────────────────────────────────────────────────────
elif page == "⚙️ Batch Scorer":
    st.title("⚙️ Batch Transaction Scorer")
    st.markdown("Upload a CSV file of transactions to score in bulk.")

    uploaded = st.file_uploader("Upload transactions CSV", type="csv")
    if uploaded:
        df = pd.read_csv(uploaded)
        st.write(f"Loaded **{len(df):,}** transactions.")
        st.dataframe(df.head())

        if st.button("🚀 Score All Transactions", type="primary"):
            predictor = get_predictor(model_choice)
            if predictor is None:
                st.error("No trained model found. Run `python main.py` first.")
            else:
                with st.spinner("Scoring …"):
                    records = df.to_dict("records")
                    results = predictor.batch_predict(records)
                    df["fraud_score"] = results["score"].values
                    df["prediction"]  = results["prediction"].values
                    df["risk_level"]  = results["risk_level"].values

                st.success("✅ Scoring complete!")
                st.dataframe(df[["fraud_score","prediction","risk_level"]].head(20))

                csv = df.to_csv(index=False).encode()
                st.download_button("⬇️ Download Results", csv,
                                   "scored_transactions.csv", "text/csv")
    else:
        st.info("Upload a CSV with columns: Time, V1–V28, Amount")
        st.markdown("**Sample format:**")
        sample = pd.DataFrame({
            "Time": [0], "Amount": [149.62],
            **{f"V{i}": [round(np.random.randn(), 4)] for i in range(1, 29)},
        })
        st.dataframe(sample)
