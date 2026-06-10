"""
dashboard.py — Step 5: Streamlit Dashboard for ThreatLens.

Layout:
  - Left panel:  Upload CSV or enter single connection manually
  - Centre:      Color-coded prediction results table
  - Right panel: Pie chart + confidence histogram
  - Bottom:      Confusion matrix heatmap from metrics.json

Run: streamlit run dashboard.py
Requires: FastAPI backend running on port 8000
"""

import json
import os
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_URL = "http://localhost:8000"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CATEGORIES = ["Normal", "DoS", "Probe", "R2L", "U2R"]

# Color scheme for threat categories
CATEGORY_COLORS = {
    "Normal": "#2ecc71",   # Green
    "DoS": "#e74c3c",      # Red
    "Probe": "#f39c12",    # Orange
    "R2L": "#9b59b6",      # Purple
    "U2R": "#e91e63",      # Pink
}

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ThreatLens — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .threat-badge {
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
    }
    .threat-high { background-color: #fce4ec; color: #c62828; }
    .threat-normal { background-color: #e8f5e9; color: #2e7d32; }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .stDataFrame { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


def check_api():
    """Check if FastAPI backend is running."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        return resp.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def predict_single(input_data):
    """Send single prediction request to API."""
    try:
        resp = requests.post(f"{API_URL}/predict", json=input_data, timeout=10)
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"API error: {resp.text}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")
        return None


def predict_batch(df):
    """Send batch predictions for a DataFrame of connections."""
    results = []
    progress = st.progress(0)
    for i, row in df.iterrows():
        input_data = row.to_dict()
        result = predict_single(input_data)
        if result:
            result["row_index"] = i
            results.append(result)
        progress.progress((i + 1) / len(df))
    progress.empty()
    return results


def load_metrics():
    """Load metrics from metrics.json (works even without API running)."""
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    # Try API fallback
    try:
        resp = requests.get(f"{API_URL}/stats", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def color_threat(val):
    """Color-code threat categories in the table."""
    if val == "Normal":
        return "background-color: #e8f5e9; color: #2e7d32;"
    elif val in ["DoS", "U2R"]:
        return "background-color: #fce4ec; color: #c62828;"
    elif val == "Probe":
        return "background-color: #fff3e0; color: #e65100;"
    elif val == "R2L":
        return "background-color: #f3e5f5; color: #6a1b9a;"
    return ""


# ===========================================================================
# MAIN LAYOUT
# ===========================================================================
st.markdown('<h1 class="main-header">🛡️ ThreatLens</h1>', unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#666; margin-top:-10px;'>"
    "Network Intrusion Detection System — Powered by Machine Learning</p>",
    unsafe_allow_html=True,
)

# API status indicator
api_ok = check_api()
if api_ok:
    st.success("✅ API Connected (localhost:8000)")
else:
    st.warning("⚠️ API not running. Start it with: `uvicorn main:app --port 8000`  \nMetrics will still load from local files.")

st.markdown("---")

# ---------------------------------------------------------------------------
# LEFT PANEL: Input
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📡 Input Connection Data")

    input_mode = st.radio("Input Mode", ["Manual Entry", "Upload CSV"], index=0)

    if input_mode == "Manual Entry":
        st.subheader("Connection Features")

        duration = st.number_input("duration", value=0, min_value=0)
        protocol_type = st.selectbox("protocol_type", ["tcp", "udp", "icmp"], index=0)
        service = st.selectbox(
            "service",
            ["http", "smtp", "ftp", "ftp_data", "telnet", "ssh", "domain_u",
             "private", "other", "finger", "pop_3", "imap4", "eco_i", "ecr_i"],
            index=0,
        )
        flag = st.selectbox(
            "flag",
            ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH", "RSTOS0"],
            index=0,
        )
        src_bytes = st.number_input("src_bytes", value=232, min_value=0)
        dst_bytes = st.number_input("dst_bytes", value=8153, min_value=0)
        land = st.selectbox("land", [0, 1], index=0)
        wrong_fragment = st.number_input("wrong_fragment", value=0, min_value=0)
        urgent = st.number_input("urgent", value=0, min_value=0)

        # Additional features (collapsible)
        with st.expander("Advanced Features (optional)"):
            hot = st.number_input("hot", value=0, min_value=0)
            num_failed_logins = st.number_input("num_failed_logins", value=0, min_value=0)
            logged_in = st.selectbox("logged_in", [0, 1], index=0)
            count = st.number_input("count", value=0, min_value=0)
            srv_count = st.number_input("srv_count", value=0, min_value=0)
            serror_rate = st.number_input("serror_rate", value=0.0, min_value=0.0, max_value=1.0)
            rerror_rate = st.number_input("rerror_rate", value=0.0, min_value=0.0, max_value=1.0)
            same_srv_rate = st.number_input("same_srv_rate", value=0.0, min_value=0.0, max_value=1.0)
            diff_srv_rate = st.number_input("diff_srv_rate", value=0.0, min_value=0.0, max_value=1.0)
            dst_host_count = st.number_input("dst_host_count", value=0, min_value=0)
            dst_host_srv_count = st.number_input("dst_host_srv_count", value=0, min_value=0)

        predict_btn = st.button("🔍 Predict", type="primary", use_container_width=True)

    else:
        st.subheader("Upload CSV File")
        st.caption("CSV should have columns matching NSL-KDD features")
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        predict_btn = st.button("🔍 Predict All", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# CENTRE + RIGHT: Results
# ---------------------------------------------------------------------------
if predict_btn:
    if input_mode == "Manual Entry":
        input_data = {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "land": land,
            "wrong_fragment": wrong_fragment,
            "urgent": urgent,
            "hot": hot if 'hot' in dir() else 0,
            "num_failed_logins": num_failed_logins if 'num_failed_logins' in dir() else 0,
            "logged_in": logged_in if 'logged_in' in dir() else 0,
            "count": count if 'count' in dir() else 0,
            "srv_count": srv_count if 'srv_count' in dir() else 0,
            "serror_rate": serror_rate if 'serror_rate' in dir() else 0,
            "rerror_rate": rerror_rate if 'rerror_rate' in dir() else 0,
            "same_srv_rate": same_srv_rate if 'same_srv_rate' in dir() else 0,
            "diff_srv_rate": diff_srv_rate if 'diff_srv_rate' in dir() else 0,
            "dst_host_count": dst_host_count if 'dst_host_count' in dir() else 0,
            "dst_host_srv_count": dst_host_srv_count if 'dst_host_srv_count' in dir() else 0,
        }

        if not api_ok:
            st.error("API is not running. Start the FastAPI server first.")
        else:
            result = predict_single(input_data)
            if result:
                # Display single prediction result
                col1, col2, col3 = st.columns(3)
                with col1:
                    threat_color = "#e74c3c" if result["is_threat"] else "#2ecc71"
                    st.metric("Threat Category", result["threat_category"])
                with col2:
                    st.metric("Confidence", f"{result['confidence']:.1%}")
                with col3:
                    status = "⚠️ THREAT" if result["is_threat"] else "✅ NORMAL"
                    st.metric("Status", status)

                st.info(f"**Top Risk Factors:** {', '.join(result['top_risk_factors'])}")

                # Store for charts
                st.session_state["results"] = [result]

    elif input_mode == "Upload CSV" and uploaded_file is not None:
        if not api_ok:
            st.error("API is not running. Start the FastAPI server first.")
        else:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(df)} connections. Running predictions...")
            results = predict_batch(df)

            if results:
                st.session_state["results"] = results

                # Build results DataFrame
                results_df = pd.DataFrame([
                    {
                        "#": r.get("row_index", i),
                        "Category": r["threat_category"],
                        "Confidence": f"{r['confidence']:.1%}",
                        "Threat": "⚠️ YES" if r["is_threat"] else "✅ NO",
                        "Risk Factors": ", ".join(r["top_risk_factors"]),
                    }
                    for i, r in enumerate(results)
                ])

                # Color-coded table
                st.subheader("🔎 Prediction Results")
                styled = results_df.style.map(
                    color_threat, subset=["Category"]
                )
                st.dataframe(styled, use_container_width=True, height=400)

    elif input_mode == "Upload CSV":
        st.info("Please upload a CSV file first.")


# ---------------------------------------------------------------------------
# CHARTS (right panel equivalent — shown below results)
# ---------------------------------------------------------------------------
if "results" in st.session_state and len(st.session_state["results"]) > 0:
    results = st.session_state["results"]

    st.markdown("---")
    st.subheader("📊 Detection Analytics")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        # Pie chart of threat categories
        categories = [r["threat_category"] for r in results]
        cat_counts = pd.Series(categories).value_counts()

        fig_pie = px.pie(
            names=cat_counts.index,
            values=cat_counts.values,
            title="Threat Category Distribution",
            color=cat_counts.index,
            color_discrete_map=CATEGORY_COLORS,
            hole=0.4,
        )
        fig_pie.update_layout(
            font=dict(size=13),
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
            margin=dict(t=50, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        # Confidence score histogram
        confidences = [r["confidence"] for r in results]
        fig_hist = px.histogram(
            x=confidences,
            nbins=20,
            title="Confidence Score Distribution",
            labels={"x": "Confidence", "count": "Count"},
            color_discrete_sequence=["#667eea"],
        )
        fig_hist.update_layout(
            font=dict(size=13),
            margin=dict(t=50, b=20, l=20, r=20),
            bargap=0.05,
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ---------------------------------------------------------------------------
# BOTTOM: Model Metrics & Confusion Matrix
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("📈 Model Performance")

metrics = load_metrics()
if metrics:
    # Model selector
    best_model = metrics.get("best_model", "Unknown")
    st.caption(f"Best model: **{best_model}**")

    # Metric cards
    models_data = metrics.get("models", {})
    tabs = st.tabs(["Random Forest", "XGBoost", "Isolation Forest"])

    for tab, (model_key, model_name) in zip(tabs, [
        ("random_forest", "Random Forest"),
        ("xgboost", "XGBoost"),
        ("isolation_forest", "Isolation Forest"),
    ]):
        with tab:
            m = models_data.get(model_key, {})
            if not m:
                st.warning(f"No metrics found for {model_name}")
                continue

            # Metric cards row
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{m.get('accuracy', 0):.2%}")
            m2.metric("Precision", f"{m.get('precision', 0):.2%}")
            m3.metric("Recall", f"{m.get('recall', 0):.2%}")
            m4.metric("F1 Score", f"{m.get('f1_score', 0):.2%}")
            m5.metric("ROC-AUC", f"{m.get('roc_auc', 0):.2%}")

            # CV scores if available
            if "cv_accuracy" in m:
                st.caption(f"5-Fold CV Accuracy: {m['cv_accuracy']:.4f} | CV F1: {m['cv_f1']:.4f}")

            # Confusion matrix heatmap
            cm = m.get("confusion_matrix")
            if cm:
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm,
                    x=CATEGORIES,
                    y=CATEGORIES,
                    colorscale="RdYlGn_r",
                    text=[[str(val) for val in row] for row in cm],
                    texttemplate="%{text}",
                    textfont={"size": 14},
                    hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                ))
                fig_cm.update_layout(
                    title=f"{model_name} — Confusion Matrix",
                    xaxis_title="Predicted",
                    yaxis_title="Actual",
                    font=dict(size=13),
                    height=450,
                    margin=dict(t=50, b=50),
                )
                st.plotly_chart(fig_cm, use_container_width=True)

            # Per-class metrics
            per_class = m.get("per_class")
            if per_class:
                pc_df = pd.DataFrame(per_class).T
                pc_df.index.name = "Category"
                st.dataframe(pc_df, use_container_width=True)

    # Feature importance
    feat_imp = metrics.get("feature_importance", [])
    if feat_imp:
        st.subheader("🔑 Top Feature Importance")
        fig_imp = px.bar(
            x=[f["importance"] for f in feat_imp],
            y=[f["feature"] for f in feat_imp],
            orientation="h",
            title="Top 10 Most Important Features",
            labels={"x": "Importance", "y": "Feature"},
            color_discrete_sequence=["#764ba2"],
        )
        fig_imp.update_layout(
            yaxis=dict(autorange="reversed"),
            font=dict(size=13),
            height=400,
            margin=dict(t=50, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

else:
    st.info("No metrics available. Run `python train.py` to generate model metrics.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.8rem;'>"
    "ThreatLens v1.0 — NSL-KDD Intrusion Detection System"
    "</p>",
    unsafe_allow_html=True,
)
