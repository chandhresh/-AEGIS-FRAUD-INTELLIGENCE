import streamlit as st
from streamlit_autorefresh import st_autorefresh
import redis
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime, timedelta
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Aegis Fraud Intelligence", 
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "Aegis - Advanced Fraud Detection System"
    }
)

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Metrics styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #1f2937;
    }
    
    /* Card-like containers */
    .css-1r6slb0 {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1f2937 0%, #111827 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Title styling */
    h1 {
        color: white;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        font-weight: 800;
        letter-spacing: 1px;
    }
    
    h2, h3 {
        color: #1f2937;
        font-weight: 700;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: 600;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15);
    }
    
    /* Alert boxes */
    .alert-box {
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        font-weight: 600;
    }
    
    .alert-critical {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
    }
    
    .alert-warning {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
    }
    
    .alert-safe {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
col_header1, col_header2, col_header3 = st.columns([1, 2, 1])
with col_header2:
    st.markdown("<h1 style='text-align: center;'> AEGIS FRAUD INTELLIGENCE</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: white; font-size: 1.1rem;'>Real-Time Transaction Monitoring & Threat Detection</p>", unsafe_allow_html=True)

# -------------------- AUTO REFRESH (10 seconds) --------------------
refresh_rate = st.sidebar.slider("🔄 Refresh Rate (seconds)", 1, 30, 10) * 1000
st_autorefresh(interval=refresh_rate, key="auto_refresh")

# -------------------- REDIS CONNECTION --------------------
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
try:
    r = redis.from_url(REDIS_URL)
    r.ping()
    connection_status = "🟢 Connected"
except Exception as e:
    connection_status = f"🔴 Disconnected: {str(e)}"
    st.error(f"Redis connection failed: {e}")

# -------------------- SIDEBAR OPTIONS --------------------
with st.sidebar:
    st.markdown("### ⚙️ Dashboard Controls")
    st.markdown(f"**Status:** {connection_status}")
    st.markdown(f"**Last Update:** {datetime.now().strftime('%H:%M:%S')}")
    st.markdown("---")
    
    window = st.selectbox("📊 Data Window", options=[50, 100, 200, 500, 1000], index=1)
    top_n = st.slider("🏆 Top N Rankings", min_value=5, max_value=50, value=15)
    
    st.markdown("---")
    st.markdown("### 🎨 Display Options")
    show_safe_details = st.checkbox("Show Safe Transaction Details", value=False)
    show_ml_scores = st.checkbox("Show ML Score Breakdown", value=True)
    show_advanced_analytics = st.checkbox("Advanced Analytics", value=True)
    
    st.markdown("---")
    st.markdown("### 🔔 Alert Thresholds")
    high_risk_threshold = st.slider("High Risk Score", 0.0, 1.0, 0.75, 0.05)
    medium_risk_threshold = st.slider("Medium Risk Score", 0.0, 1.0, 0.50, 0.05)
    
    st.markdown("---")
    csv_export = st.checkbox("📥 Enable CSV Export", value=True)

# -------------------- FETCH DATA --------------------
try:
    items = r.lrange("results", 0, window)
    rows = []
    for i in items:
        try:
            rows.append(json.loads(i))
        except Exception:
            pass
except Exception as e:
    st.error(f"Failed to fetch data: {e}")
    rows = []

if len(rows) == 0:
    st.warning("⚠️ No transactions found in Redis. Waiting for data from scorer...")
    st.stop()

df = pd.DataFrame(rows)

# Ensure columns exist
expected_cols = [
    "transaction_id", "user_id", "amount", "currency", "merchant_id",
    "merchant_country", "device_type", "timestamp", "card_present",
    "ml_score", "ae_score", "combined_score", "is_fraud", "fraud_reasons"
]
for c in expected_cols:
    if c not in df.columns:
        df[c] = None

# -------------------- DATA PROCESSING --------------------
df = df[::-1].reset_index(drop=True)

if df["timestamp"].notna().any():
    try:
        df["ts"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", errors="coerce")
    except Exception:
        df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
else:
    df["ts"] = pd.NaT

df_window = df.tail(window).copy().reset_index(drop=True)

# Add risk categories
def categorize_risk(score):
    if pd.isna(score):
        return "Unknown"
    elif score >= high_risk_threshold:
        return "Critical"
    elif score >= medium_risk_threshold:
        return "High"
    elif score >= 0.25:
        return "Medium"
    else:
        return "Low"

df_window["risk_level"] = df_window["combined_score"].apply(categorize_risk)

# -------------------- KEY METRICS --------------------
st.markdown("## 📈 Real-Time Metrics")

total_tx = len(df_window)
fraud_count = int(df_window["is_fraud"].sum()) if df_window["is_fraud"].notna().any() else 0
fraud_rate = (fraud_count / total_tx * 100) if total_tx > 0 else 0
avg_score = float(df_window["combined_score"].dropna().mean()) if df_window["combined_score"].notna().any() else 0.0

critical_tx = len(df_window[df_window["risk_level"] == "Critical"])
high_risk_tx = len(df_window[df_window["risk_level"] == "High"])
total_amount = df_window["amount"].sum() if df_window["amount"].notna().any() else 0

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.metric("💳 Total Transactions", f"{total_tx:,}", delta=f"{len(df) - total_tx:,} total")
    
with k2:
    st.metric("🚨 Fraud Detected", fraud_count, delta=f"{fraud_rate:.1f}%", delta_color="inverse")
    
with k3:
    st.metric("⚡ Avg Risk Score", f"{avg_score:.3f}", delta=f"{avg_score - 0.5:.3f}" if avg_score > 0 else None)
    
with k4:
    st.metric("🔴 Critical Alerts", critical_tx, delta=f"{high_risk_tx} high")
    
with k5:
    st.metric("💰 Total Volume", f"₹{total_amount:,.2f}")

# -------------------- ALERT BANNER --------------------
if critical_tx > 0:
    st.markdown(f"""
    <div class="alert-box alert-critical">
        🚨 CRITICAL: {critical_tx} high-risk transactions require immediate attention!
    </div>
    """, unsafe_allow_html=True)
elif fraud_count > total_tx * 0.15:
    st.markdown(f"""
    <div class="alert-box alert-warning">
        ⚠️ WARNING: Fraud rate at {fraud_rate:.1f}% - above normal threshold
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="alert-box alert-safe">
        ✅ SYSTEM NOMINAL: All metrics within acceptable ranges
    </div>
    """, unsafe_allow_html=True)

# -------------------- REAL-TIME CHARTS --------------------
st.markdown("## 📊 Live Monitoring")

col1, col2 = st.columns([2, 1])

with col1:
    # Time series with risk levels
    if not df_window["ts"].isna().all():
        fig_timeline = px.scatter(
            df_window, 
            x="ts", 
            y="combined_score",
            color="risk_level",
            size="amount",
            hover_data=["transaction_id", "user_id", "merchant_country"],
            title="🕐 Real-Time Fraud Score Timeline",
            color_discrete_map={
                "Critical": "#ef4444",
                "High": "#f59e0b",
                "Medium": "#eab308",
                "Low": "#10b981",
                "Unknown": "#6b7280"
            }
        )
        fig_timeline.update_layout(
            height=400,
            plot_bgcolor='rgba(255,255,255,0.9)',
            paper_bgcolor='rgba(255,255,255,0)',
            font=dict(size=12),
            hovermode='x unified'
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

with col2:
    # Risk distribution pie
    risk_dist = df_window["risk_level"].value_counts()
    fig_pie = px.pie(
        values=risk_dist.values,
        names=risk_dist.index,
        title="🎯 Risk Distribution",
        color=risk_dist.index,
        color_discrete_map={
            "Critical": "#ef4444",
            "High": "#f59e0b",
            "Medium": "#eab308",
            "Low": "#10b981",
            "Unknown": "#6b7280"
        },
        hole=0.4
    )
    fig_pie.update_layout(height=400)
    st.plotly_chart(fig_pie, use_container_width=True)

col_g1, col_g2 = st.columns(2)

with col_g1:
    target_rate = 12.0
    gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=fraud_rate,
        title={"text": "Fraud Rate Monitor", "font": {"size": 24}},
        delta={"reference": target_rate, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#10b981"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "darkgray"},
            "bar": {"color": "#ef4444" if fraud_rate > target_rate else "#10b981", "thickness": 0.75},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
            "steps": [
                {"range": [0, target_rate], "color": "#d1fae5"},
                {"range": [target_rate, 100], "color": "#fee2e2"}
            ],
            "threshold": {
                "line": {"color": "#dc2626", "width": 4},
                "thickness": 0.75,
                "value": target_rate
            }
        }
    ))
    gauge.update_layout(height=300, font={"size": 16})
    st.plotly_chart(gauge, use_container_width=True)

with col_g2:
    # Transaction velocity (last hour simulation)
    recent_count = len(df_window.tail(20))
    velocity_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=recent_count,
        title={"text": "Transaction Velocity", "font": {"size": 24}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#667eea", "thickness": 0.75},
            "steps": [
                {"range": [0, 30], "color": "#dbeafe"},
                {"range": [30, 70], "color": "#93c5fd"},
                {"range": [70, 100], "color": "#3b82f6"}
            ]
        }
    ))
    velocity_gauge.update_layout(height=300, font={"size": 16})
    st.plotly_chart(velocity_gauge, use_container_width=True)

# -------------------- ADVANCED ANALYTICS --------------------
if show_advanced_analytics:
    st.markdown("## 🔍 Advanced Analytics")
    
    col_a1, col_a2, col_a3 = st.columns(3)
    
    with col_a1:
        # Device breakdown
        if df_window["device_type"].notna().any():
            device_fraud = df_window.groupby("device_type").agg({
                "is_fraud": "sum",
                "combined_score": "mean"
            }).reset_index()
            device_fraud.columns = ["Device", "Fraud Count", "Avg Score"]
            
            fig_device = px.bar(
                device_fraud,
                x="Device",
                y="Fraud Count",
                color="Avg Score",
                title="📱 Device Risk Analysis",
                color_continuous_scale="Reds"
            )
            fig_device.update_layout(height=350)
            st.plotly_chart(fig_device, use_container_width=True)
    
    with col_a2:
        # Country heatmap
        if df_window["merchant_country"].notna().any():
            country_stats = df_window.groupby("merchant_country").agg({
                "combined_score": "mean",
                "is_fraud": "sum"
            }).sort_values("combined_score", ascending=False).head(10)
            
            fig_country = px.bar(
                country_stats.reset_index(),
                x="merchant_country",
                y="combined_score",
                title="🌍 Top Risk Countries",
                color="combined_score",
                color_continuous_scale="Reds"
            )
            fig_country.update_layout(height=350)
            st.plotly_chart(fig_country, use_container_width=True)
    
    with col_a3:
        # Amount distribution
        if df_window["amount"].notna().any():
            fig_amount = px.histogram(
                df_window,
                x="amount",
                color="is_fraud",
                title="💵 Transaction Amount Distribution",
                nbins=30,
                color_discrete_map={True: "#ef4444", False: "#10b981"}
            )
            fig_amount.update_layout(height=350)
            st.plotly_chart(fig_amount, use_container_width=True)

# -------------------- ML SCORE BREAKDOWN --------------------
if show_ml_scores and "ml_score" in df_window.columns:
    st.markdown("## 🤖 ML Model Performance")
    
    col_ml1, col_ml2 = st.columns(2)
    
    with col_ml1:
        # ML vs AE scores scatter
        fig_scatter = px.scatter(
            df_window,
            x="ml_score",
            y="ae_score",
            color="is_fraud",
            size="amount",
            title="ML Score vs Anomaly Score",
            labels={"ml_score": "ML Score", "ae_score": "Anomaly Score"},
            color_discrete_map={True: "#ef4444", False: "#10b981"}
        )
        fig_scatter.update_layout(height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col_ml2:
        # Score comparison
        score_comparison = df_window[["ml_score", "ae_score", "combined_score"]].mean()
        fig_scores = go.Figure(data=[
            go.Bar(name="Average Scores", x=score_comparison.index, y=score_comparison.values,
                   marker_color=["#3b82f6", "#8b5cf6", "#ef4444"])
        ])
        fig_scores.update_layout(title="Model Score Comparison", height=400)
        st.plotly_chart(fig_scores, use_container_width=True)

# -------------------- GEOSPATIAL MAP --------------------
st.markdown("## 🗺️ Global Transaction Map")

country_coords = {
    "IN": [20.5937, 78.9629], "US": [37.0902, -95.7129], "GB": [55.3781, -3.4360],
    "AE": [23.4241, 53.8478], "SG": [1.3521, 103.8198], "DE": [51.1657, 10.4515],
    "FR": [46.2276, 2.2137], "CN": [35.8617, 104.1954], "JP": [36.2048, 138.2529],
    "AU": [-25.2744, 133.7751], "CA": [56.1304, -106.3468], "BR": [-14.2350, -51.9253]
}

df_window["lat"] = df_window["merchant_country"].map(lambda x: country_coords.get(x, [0, 0])[0])
df_window["lon"] = df_window["merchant_country"].map(lambda x: country_coords.get(x, [0, 0])[1])

if len(df_window) > 0:
    fig_map = px.scatter_geo(
        df_window,
        lat="lat",
        lon="lon",
        color="risk_level",
        hover_name="merchant_country",
        hover_data=["transaction_id", "amount", "combined_score"],
        size="amount",
        projection="natural earth",
        title="Live Transaction Heatmap",
        color_discrete_map={
            "Critical": "#ef4444",
            "High": "#f59e0b",
            "Medium": "#eab308",
            "Low": "#10b981",
            "Unknown": "#6b7280"
        }
    )
    fig_map.update_geos(showcountries=True, countrycolor="lightgray")
    fig_map.update_layout(height=500)
    st.plotly_chart(fig_map, use_container_width=True)

# -------------------- TOP RISK ENTITIES --------------------
st.markdown("## 🎯 High-Risk Entities")

col_r1, col_r2, col_r3 = st.columns(3)

with col_r1:
    st.markdown("### 🏪 Top Risk Merchants")
    if "merchant_id" in df_window.columns and df_window["merchant_id"].notna().any():
        merchant_risk = df_window.groupby("merchant_id").agg({
            "combined_score": "mean",
            "is_fraud": "sum"
        }).sort_values("combined_score", ascending=False).head(10)
        
        for idx, (merchant, row) in enumerate(merchant_risk.iterrows(), 1):
            score = row["combined_score"]
            color = "#ef4444" if score > high_risk_threshold else "#f59e0b" if score > medium_risk_threshold else "#10b981"
            st.markdown(f"{idx}. **{merchant}** <span style='color:{color}'>■</span> {score:.3f}", unsafe_allow_html=True)

with col_r2:
    st.markdown("### 👤 Top Risk Users")
    if "user_id" in df_window.columns and df_window["user_id"].notna().any():
        user_risk = df_window.groupby("user_id").agg({
            "combined_score": "mean",
            "is_fraud": "sum"
        }).sort_values("combined_score", ascending=False).head(10)
        
        for idx, (user, row) in enumerate(user_risk.iterrows(), 1):
            score = row["combined_score"]
            color = "#ef4444" if score > high_risk_threshold else "#f59e0b" if score > medium_risk_threshold else "#10b981"
            st.markdown(f"{idx}. **{user}** <span style='color:{color}'>■</span> {score:.3f}", unsafe_allow_html=True)

with col_r3:
    st.markdown("### 🌐 Top Risk Countries")
    if "merchant_country" in df_window.columns and df_window["merchant_country"].notna().any():
        country_risk = df_window.groupby("merchant_country").agg({
            "combined_score": "mean",
            "is_fraud": "sum"
        }).sort_values("combined_score", ascending=False).head(10)
        
        for idx, (country, row) in enumerate(country_risk.iterrows(), 1):
            score = row["combined_score"]
            color = "#ef4444" if score > high_risk_threshold else "#f59e0b" if score > medium_risk_threshold else "#10b981"
            st.markdown(f"{idx}. **{country}** <span style='color:{color}'>■</span> {score:.3f}", unsafe_allow_html=True)

# -------------------- RECENT TRANSACTIONS --------------------
st.markdown("## 📋 Recent Transactions")

# Add fraud description info box
with st.expander("ℹ️ Common Fraud Transaction Patterns", expanded=False):
    st.markdown("""
    ### 🚨 Typical Fraud Indicators:
    
    **1. High-Value Transactions (₹50,000+)**
    - Unusually large amounts compared to user history
    - Multiple high-value transactions in short time periods
    - Round number amounts (e.g., ₹50,000, ₹1,00,000)
    
    **2. Geographic Anomalies**
    - Transactions from high-risk countries (different from user's location)
    - Multiple countries within minutes
    - Card-not-present transactions from foreign merchants
    
    **3. Suspicious Timing Patterns**
    - Transactions during odd hours (2 AM - 5 AM)
    - Rapid succession of purchases (< 5 minutes apart)
    - Weekend/holiday activity spikes
    
    **4. Device & Behavioral Red Flags**
    - New device used for high-value purchase
    - Mobile app transactions from unfamiliar locations
    - Multiple failed authentication attempts
    
    **5. Merchant Risk Factors**
    - High-risk merchant categories (electronics, jewelry, gift cards)
    - Newly registered or suspicious merchants
    - Merchants with high chargeback rates
    
    **6. Velocity Checks Failed**
    - Exceeding daily transaction limits
    - Too many transactions per hour
    - Sudden change in spending patterns
    
    **7. Card Security Issues**
    - Card-not-present (CNP) transactions
    - Mismatched billing/shipping addresses
    - CVV verification failures
    """)

# Filter controls
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    filter_risk = st.multiselect("Risk Level", options=["Critical", "High", "Medium", "Low"], default=["Critical", "High"])
with col_f2:
    filter_fraud = st.selectbox("Fraud Status", options=["All", "Fraud Only", "Safe Only"], index=0)
with col_f3:
    show_rows = st.slider("Show Rows", 10, 100, 25)

# Apply filters
filtered_df = df_window.copy()
if filter_risk:
    filtered_df = filtered_df[filtered_df["risk_level"].isin(filter_risk)]
if filter_fraud == "Fraud Only":
    filtered_df = filtered_df[filtered_df["is_fraud"] == True]
elif filter_fraud == "Safe Only":
    filtered_df = filtered_df[filtered_df["is_fraud"] == False]

# Display table
display_cols = ["transaction_id", "ts", "user_id", "amount", "currency", "merchant_id", 
                "merchant_country", "device_type", "risk_level", "combined_score", "is_fraud"]
existing_cols = [c for c in display_cols if c in filtered_df.columns]

# Color-code the dataframe
def highlight_risk(row):
    if row["risk_level"] == "Critical":
        return ['background-color: #fee2e2'] * len(row)
    elif row["risk_level"] == "High":
        return ['background-color: #fef3c7'] * len(row)
    else:
        return [''] * len(row)

styled_df = filtered_df[existing_cols].tail(show_rows).sort_values("ts", ascending=False)
st.dataframe(styled_df, use_container_width=True, height=400)

# -------------------- TRANSACTION DETAILS --------------------
st.markdown("## 🔎 Transaction Inspector")

if len(filtered_df) > 0:
    selected_tx = st.selectbox(
        "Select Transaction ID", 
        options=list(filtered_df["transaction_id"].astype(str).unique())
    )
    
    if selected_tx:
        tx_detail = filtered_df[filtered_df["transaction_id"].astype(str) == str(selected_tx)].iloc[0]
        
        col_d1, col_d2 = st.columns([1, 2])
        
        with col_d1:
            risk_color = {
                "Critical": "#ef4444",
                "High": "#f59e0b",
                "Medium": "#eab308",
                "Low": "#10b981"
            }.get(tx_detail.get("risk_level"), "#6b7280")
            
            st.markdown(f"""
            ### Transaction Summary
            **ID:** {tx_detail.get('transaction_id')}  
            **Risk Level:** <span style='color:{risk_color}; font-weight:bold'>{tx_detail.get('risk_level')}</span>  
            **Fraud Status:** {'🚨 FRAUD' if tx_detail.get('is_fraud') else '✅ SAFE'}  
            **Score:** {tx_detail.get('combined_score', 0):.4f}  
            **Amount:** ₹{tx_detail.get('amount', 0):,.2f} {tx_detail.get('currency', '')}  
            **Time:** {tx_detail.get('ts')}
            """, unsafe_allow_html=True)
            
            if tx_detail.get("fraud_reasons"):
                st.markdown("### 🎯 Fraud Indicators")
                for reason in tx_detail.get("fraud_reasons", []):
                    st.markdown(f"- {reason}")
        
        with col_d2:
            st.markdown("### 📊 Score Breakdown")
            if show_ml_scores:
                scores = {
                    "ML Model": tx_detail.get("ml_score", 0),
                    "Anomaly Engine": tx_detail.get("ae_score", 0),
                    "Combined": tx_detail.get("combined_score", 0)
                }
                
                fig_breakdown = go.Figure(data=[
                    go.Bar(x=list(scores.keys()), y=list(scores.values()),
                           marker_color=["#3b82f6", "#8b5cf6", "#ef4444"])
                ])
                fig_breakdown.update_layout(height=300, showlegend=False)
                st.plotly_chart(fig_breakdown, use_container_width=True)
            
            st.markdown("### 📄 Full Transaction Data")
            st.json(tx_detail.to_dict())

# -------------------- EXPORT OPTIONS --------------------
if csv_export:
    st.markdown("## 📥 Data Export")
    col_e1, col_e2 = st.columns(2)
    
    with col_e1:
        csv_data = filtered_df.to_csv(index=False)
        st.download_button(
            "📊 Download Filtered Data (CSV)",
            data=csv_data,
            file_name=f"aegis_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col_e2:
        fraud_only = filtered_df[filtered_df["is_fraud"] == True]
        fraud_csv = fraud_only.to_csv(index=False)
        st.download_button(
            "🚨 Download Fraud Cases Only (CSV)",
            data=fraud_csv,
            file_name=f"aegis_fraud_cases_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

# -------------------- FOOTER --------------------
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: white; padding: 20px;'>
    <p style='font-size: 0.9rem;'>🛡️ Aegis Fraud Intelligence System | Powered by Advanced ML & Real-Time Analytics</p>
    <p style='font-size: 0.8rem;'>Dashboard refresh rate: {refresh_rate}ms | Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
</div>
""", unsafe_allow_html=True)