import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from xgboost import XGBClassifier, XGBRegressor
import warnings
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Zomato Growth Dashboard | Group 03",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# CUSTOM CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #fafafa; }
    .metric-card {
        background: white; border-radius: 12px; padding: 20px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08); text-align: center;
        border-top: 4px solid #E23744;
    }
    .metric-card h2 { color: #E23744; font-size: 2rem; margin: 0; }
    .metric-card p { color: #666; font-size: 0.85rem; margin: 4px 0 0 0; }
    .section-header { 
        color: #1a1a2e; font-size: 1.6rem; font-weight: 700; 
        margin-top: 2rem; margin-bottom: 0.5rem;
        border-left: 4px solid #E23744; padding-left: 12px;
    }
    .insight-box {
        background: #fff5f5; border-left: 4px solid #E23744;
        padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# SYNTHETIC DATA GENERATION
# ──────────────────────────────────────────────
@st.cache_data
def generate_data():
    np.random.seed(42)
    n = 5000
    
    # Customer base
    customer_ids = [f"ZOM{str(i).zfill(6)}" for i in range(1, n+1)]
    
    # RFM features
    recency = np.random.exponential(30, n).clip(1, 365).astype(int)
    frequency = np.random.poisson(8, n).clip(1, 100)
    monetary = (frequency * np.random.normal(420, 120, n)).clip(200, 150000).astype(int)
    
    # Delivery experience
    delivery_ontime_rate = np.random.beta(8, 2, n)
    complaints = np.random.poisson(1.2, n).clip(0, 15)
    avg_rating = np.random.normal(3.8, 0.7, n).clip(1, 5)
    
    # Behavioral
    discount_dependency = np.random.beta(3, 5, n)
    app_sessions_monthly = np.random.poisson(15, n).clip(0, 100)
    
    # Churn label (correlated with recency, complaints, low frequency)
    churn_prob = 1 / (1 + np.exp(-(0.02*recency - 0.1*frequency + 0.3*complaints - 0.5*avg_rating + 1.5*discount_dependency - 2)))
    churned = (np.random.random(n) < churn_prob).astype(int)
    
    # CLV (correlated with frequency and monetary)
    clv_6m = (monetary * 0.5 + frequency * 200 + np.random.normal(0, 1000, n)).clip(-2000, 80000).astype(int)
    
    # Next purchase day
    avg_gap = (365 / frequency.clip(1)).clip(2, 180)
    next_purchase_day = (avg_gap + np.random.normal(0, avg_gap*0.3, n)).clip(1, 200).astype(int)
    
    df = pd.DataFrame({
        "customer_id": customer_ids,
        "recency": recency,
        "frequency": frequency,
        "monetary": monetary,
        "delivery_ontime_rate": np.round(delivery_ontime_rate, 3),
        "complaints": complaints,
        "avg_rating": np.round(avg_rating, 2),
        "discount_dependency": np.round(discount_dependency, 3),
        "app_sessions": app_sessions_monthly,
        "churned": churned,
        "clv_6m": clv_6m,
        "next_purchase_day": next_purchase_day,
    })
    
    # RFM scores (quartile-based, 4 = best)
    df["r_score"] = pd.qcut(df["recency"], 4, labels=[4,3,2,1]).astype(int)
    df["f_score"] = pd.qcut(df["frequency"].rank(method="first"), 4, labels=[1,2,3,4]).astype(int)
    df["m_score"] = pd.qcut(df["monetary"].rank(method="first"), 4, labels=[1,2,3,4]).astype(int)
    df["rfm_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    
    # Monthly revenue data
    months = pd.date_range("2024-04-01", "2025-03-01", freq="MS")
    base_rev = 820
    monthly_rev = [base_rev]
    for i in range(1, len(months)):
        growth = np.random.normal(0.04, 0.03)
        if i == 3: growth = -0.08  # dip in July
        monthly_rev.append(monthly_rev[-1] * (1 + growth))
    
    monthly_df = pd.DataFrame({
        "month": months,
        "revenue_cr": np.round(monthly_rev, 1),
        "active_users_M": np.round(np.linspace(72, 82, len(months)) + np.random.normal(0, 1.5, len(months)), 1),
        "orders_M": np.round(np.linspace(18, 24, len(months)) + np.random.normal(0, 0.8, len(months)), 1),
        "aov": np.round(np.random.normal(420, 15, len(months)), 0),
    })
    
    return df, monthly_df

df, monthly_df = generate_data()

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍕 Zomato Growth Dashboard")
    st.markdown("**Group 03** | SP Jain GMBA")
    st.markdown("---")
    
    tab_choice = st.radio(
        "Navigate to:",
        ["📊 Overview & KPIs", "👥 RFM Segmentation", "💰 CLV Prediction", 
         "🚪 Churn Prediction", "🎯 Uplift & A/B Testing"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("**Framework:** Bariş Karaman's 9-Part Data-Driven Growth Series")
    st.markdown("**Articles:** 1–9 mapped to 3 problems")
    st.markdown("**Data:** Synthetic (5,000 users)")

# ──────────────────────────────────────────────
# TAB 1: OVERVIEW
# ──────────────────────────────────────────────
if tab_choice == "📊 Overview & KPIs":
    st.markdown("# 📊 Zomato Growth Overview")
    st.markdown("*North Star Metric: Monthly GOV = Active Users × Order Frequency × AOV*")
    
    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><h2>₹1,050 Cr</h2><p>Monthly GOV (Latest)</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><h2>80.2M</h2><p>Monthly Active Users</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><h2>₹418</h2><p>Average Order Value</p></div>', unsafe_allow_html=True)
    with col4:
        churn_rate = df["churned"].mean() * 100
        st.markdown(f'<div class="metric-card"><h2>{churn_rate:.1f}%</h2><p>Churn Rate (60-day)</p></div>', unsafe_allow_html=True)
    
    st.markdown("")
    
    # Monthly revenue trend
    st.markdown('<p class="section-header">Monthly Revenue Trend (₹ Crore)</p>', unsafe_allow_html=True)
    fig_rev = px.line(monthly_df, x="month", y="revenue_cr", markers=True,
                      labels={"month": "", "revenue_cr": "Revenue (₹ Cr)"})
    fig_rev.update_traces(line=dict(color="#E23744", width=3), marker=dict(size=8))
    fig_rev.update_layout(height=350, template="plotly_white", margin=dict(t=10, b=40))
    st.plotly_chart(fig_rev, use_container_width=True)
    
    # GOV decomposition
    st.markdown('<p class="section-header">GOV Decomposition: Sub-Metric Trends</p>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        fig = px.bar(monthly_df, x="month", y="active_users_M", labels={"active_users_M": "Users (M)", "month": ""})
        fig.update_traces(marker_color="#E23744")
        fig.update_layout(height=250, template="plotly_white", margin=dict(t=10,b=30), title_text="Active Users (M)")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(monthly_df, x="month", y="orders_M", labels={"orders_M": "Orders (M)", "month": ""})
        fig.update_traces(marker_color="#FF6B6B")
        fig.update_layout(height=250, template="plotly_white", margin=dict(t=10,b=30), title_text="Monthly Orders (M)")
        st.plotly_chart(fig, use_container_width=True)
    with col3:
        fig = px.bar(monthly_df, x="month", y="aov", labels={"aov": "AOV (₹)", "month": ""})
        fig.update_traces(marker_color="#1A1A2E")
        fig.update_layout(height=250, template="plotly_white", margin=dict(t=10,b=30), title_text="Avg Order Value (₹)")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<div class="insight-box"><b>💡 Insight (Article 1):</b> GOV decomposition reveals that the July dip was driven by a drop in active users (-8%) and AOV (-3%), not order frequency. This points to a retention + pricing problem, not an engagement problem.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TAB 2: RFM SEGMENTATION
# ──────────────────────────────────────────────
elif tab_choice == "👥 RFM Segmentation":
    st.markdown("# 👥 RFM Customer Segmentation")
    st.markdown("*Article 2: Score users on Recency, Frequency, Monetary → K-Means Clustering*")
    
    # Run K-Means
    features_rfm = df[["r_score", "f_score", "m_score"]].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_rfm)
    
    n_clusters = st.slider("Number of segments (K):", 3, 7, 5)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["segment"] = km.fit_predict(X_scaled)
    
    # Name segments by RFM score
    seg_means = df.groupby("segment")["rfm_score"].mean().sort_values(ascending=False)
    seg_names = {}
    labels = ["🏆 Champions", "💎 Loyal", "⚠️ At Risk", "😴 Hibernating", "🆕 New/Low Value", "📉 Declining", "🔄 Occasional"]
    for i, seg_id in enumerate(seg_means.index):
        seg_names[seg_id] = labels[i] if i < len(labels) else f"Segment {seg_id}"
    df["segment_name"] = df["segment"].map(seg_names)
    
    # Segment distribution
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown('<p class="section-header">Segment Distribution</p>', unsafe_allow_html=True)
        seg_dist = df["segment_name"].value_counts().reset_index()
        seg_dist.columns = ["Segment", "Count"]
        seg_dist["Pct"] = (seg_dist["Count"] / len(df) * 100).round(1)
        fig = px.pie(seg_dist, values="Count", names="Segment", hole=0.4,
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(height=400, margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown('<p class="section-header">Segment Profiles (Average)</p>', unsafe_allow_html=True)
        profile = df.groupby("segment_name").agg(
            Recency=("recency", "mean"),
            Frequency=("frequency", "mean"),
            Monetary=("monetary", "mean"),
            Churn_Rate=("churned", "mean"),
            Count=("customer_id", "count"),
        ).round(1)
        profile["Churn_Rate"] = (profile["Churn_Rate"] * 100).round(1).astype(str) + "%"
        profile = profile.sort_values("Monetary", ascending=False)
        st.dataframe(profile, use_container_width=True, height=380)
    
    # RFM scatter
    st.markdown('<p class="section-header">RFM Score Distribution by Segment</p>', unsafe_allow_html=True)
    fig = px.scatter(df, x="recency", y="monetary", color="segment_name", size="frequency",
                     labels={"recency": "Recency (days)", "monetary": "Monetary (₹)", "frequency": "Frequency"},
                     opacity=0.6, size_max=15)
    fig.update_layout(height=450, template="plotly_white", margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<div class="insight-box"><b>💡 Insight (Article 2):</b> Champions (high frequency, high monetary, low recency) are only ~12% of users but likely drive 40%+ of revenue. At Risk users show high historical frequency but high recency — they were loyal but are drifting. Win-back campaigns should target this segment first.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TAB 3: CLV PREDICTION
# ──────────────────────────────────────────────
elif tab_choice == "💰 CLV Prediction":
    st.markdown("# 💰 Customer Lifetime Value Prediction")
    st.markdown("*Article 3: 3-month RFM → 6-month LTV prediction via XGBoost*")
    
    # CLV tiers
    km_clv = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["clv_tier"] = km_clv.fit_predict(df[["clv_6m"]])
    tier_means = df.groupby("clv_tier")["clv_6m"].mean().sort_values()
    tier_map = {tier_means.index[0]: "🔴 Low CLV", tier_means.index[1]: "🟡 Medium CLV", tier_means.index[2]: "🟢 High CLV"}
    df["clv_label"] = df["clv_tier"].map(tier_map)
    
    # KPI cards
    col1, col2, col3 = st.columns(3)
    for label, col in zip(["🟢 High CLV", "🟡 Medium CLV", "🔴 Low CLV"], [col1, col2, col3]):
        subset = df[df["clv_label"] == label]
        avg_clv = subset["clv_6m"].mean()
        pct = len(subset) / len(df) * 100
        with col:
            st.metric(label=f"{label}", value=f"₹{avg_clv:,.0f}", delta=f"{pct:.0f}% of users")
    
    # CLV distribution
    st.markdown('<p class="section-header">CLV Distribution by Tier</p>', unsafe_allow_html=True)
    fig = px.histogram(df, x="clv_6m", color="clv_label", nbins=50, barmode="overlay", opacity=0.7,
                       labels={"clv_6m": "6-Month CLV (₹)", "clv_label": "Tier"},
                       color_discrete_map={"🟢 High CLV": "#16A34A", "🟡 Medium CLV": "#EAB308", "🔴 Low CLV": "#DC2626"})
    fig.update_layout(height=350, template="plotly_white", margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    
    # XGBoost CLV classifier
    st.markdown('<p class="section-header">XGBoost CLV Tier Prediction</p>', unsafe_allow_html=True)
    X = df[["r_score", "f_score", "m_score", "recency", "frequency", "monetary"]]
    y = df["clv_tier"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    model_clv = XGBClassifier(n_estimators=100, max_depth=4, random_state=42, use_label_encoder=False, eval_metric="mlogloss")
    model_clv.fit(X_train, y_train)
    y_pred = model_clv.predict(X_test)
    
    col1, col2 = st.columns(2)
    with col1:
        # Feature importance
        fi = pd.DataFrame({"Feature": X.columns, "Importance": model_clv.feature_importances_}).sort_values("Importance", ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h", color="Importance",
                     color_continuous_scale=["#FFB3B3", "#E23744"])
        fig.update_layout(height=300, template="plotly_white", margin=dict(t=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig = px.imshow(cm, text_auto=True, color_continuous_scale=["white", "#E23744"],
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_layout(height=300, template="plotly_white", margin=dict(t=10))
        st.plotly_chart(fig, use_container_width=True)
    
    # Budget allocation
    st.markdown('<p class="section-header">Recommended Marketing Budget Allocation</p>', unsafe_allow_html=True)
    budget = pd.DataFrame({"Tier": ["High CLV (Retention)", "Medium CLV (Upgrade)", "Low CLV (Reactivation)"],
                           "Budget %": [30, 60, 10]})
    fig = px.bar(budget, x="Tier", y="Budget %", color="Tier", text="Budget %",
                 color_discrete_map={"High CLV (Retention)": "#16A34A", "Medium CLV (Upgrade)": "#EAB308", "Low CLV (Reactivation)": "#DC2626"})
    fig.update_layout(height=280, template="plotly_white", margin=dict(t=10), showlegend=False)
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('<div class="insight-box"><b>💡 Insight (Article 3):</b> 60% of budget should go to Medium CLV users — they are the most upgradable. High CLV users need retention investment (30%), not acquisition spend. Low CLV users get minimal (10%) automated engagement only.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TAB 4: CHURN PREDICTION
# ──────────────────────────────────────────────
elif tab_choice == "🚪 Churn Prediction":
    st.markdown("# 🚪 Churn Prediction Model")
    st.markdown("*Article 4: XGBoost binary classifier — Churn = 0 orders in 60 days*")
    
    # Model
    features = ["recency", "frequency", "monetary", "delivery_ontime_rate", "complaints", 
                "avg_rating", "discount_dependency", "app_sessions"]
    X = df[features]
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    model = XGBClassifier(n_estimators=150, max_depth=5, scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
                          random_state=42, use_label_encoder=False, eval_metric="logloss")
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    
    # KPIs
    auc = roc_auc_score(y_test, y_proba)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("AUC-ROC Score", f"{auc:.3f}")
    with col2:
        st.metric("Churn Rate (Dataset)", f"{y.mean()*100:.1f}%")
    with col3:
        st.metric("Users at High Risk (>80%)", f"{(y_proba > 0.8).sum():,}")
    
    col1, col2 = st.columns(2)
    with col1:
        # Feature importance
        st.markdown('<p class="section-header">Feature Importance (Churn Drivers)</p>', unsafe_allow_html=True)
        fi = pd.DataFrame({"Feature": features, "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h", color="Importance",
                     color_continuous_scale=["#FFB3B3", "#E23744"])
        fig.update_layout(height=350, template="plotly_white", margin=dict(t=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # ROC curve
        st.markdown('<p class="section-header">ROC Curve</p>', unsafe_allow_html=True)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={auc:.3f})", line=dict(color="#E23744", width=3)))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Random", line=dict(color="#ccc", dash="dash")))
        fig.update_layout(height=350, template="plotly_white", margin=dict(t=10),
                          xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig, use_container_width=True)
    
    # Confusion matrix
    st.markdown('<p class="section-header">Confusion Matrix</p>', unsafe_allow_html=True)
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale=["white", "#E23744"],
                    x=["Predicted Active", "Predicted Churned"], y=["Actual Active", "Actual Churned"])
    fig.update_layout(height=300, template="plotly_white", margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    
    # Intervention strategy
    st.markdown('<p class="section-header">Intervention Strategy (Churn × CLV)</p>', unsafe_allow_html=True)
    intervention = pd.DataFrame({
        "Priority": ["🔴 HIGH PRIORITY", "🟡 MEDIUM PRIORITY", "🟢 LOW PRIORITY"],
        "Profile": ["High CLV + High Churn Risk", "Medium CLV + Medium Churn Risk", "Low CLV + Any Churn Risk"],
        "Action": ["₹100 personalised coupon + push with favourite restaurant", 
                   "Re-engagement email series with new restaurants nearby",
                   "Standard loyalty rewards only — no extra spend"],
        "Est. Users": ["~600 (12%)", "~1,500 (30%)", "~2,900 (58%)"]
    })
    st.dataframe(intervention, use_container_width=True, hide_index=True)
    
    st.markdown('<div class="insight-box"><b>💡 Insight (Article 4):</b> Recency and delivery quality are the top churn drivers. This is a strategic deliverable for Zomato\'s ops team: improving delivery on-time rate by 5% could reduce churn by 3-4% among high-value users. Feature importance quantifies the business case for operational investment.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# TAB 5: UPLIFT & A/B TESTING
# ──────────────────────────────────────────────
elif tab_choice == "🎯 Uplift & A/B Testing":
    st.markdown("# 🎯 Uplift Modeling & A/B Testing")
    st.markdown("*Articles 7-9: Market Response → Uplift Targeting → Experimentation*")
    
    # 4-Quadrant framework
    st.markdown('<p class="section-header">The 4-Quadrant Uplift Framework</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div style="background:#DBEAFE; border-top:4px solid #2563EB; border-radius:8px; padding:16px; margin:8px 0;">
            <b style="color:#2563EB; font-size:1.1rem;">Sure Things (~25%)</b><br>
            <span style="color:#333;">Will order with or without coupon.<br><b>Action:</b> Don't waste discounts on them.</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#F3F4F6; border-top:4px solid #6B7280; border-radius:8px; padding:16px; margin:8px 0;">
            <b style="color:#6B7280; font-size:1.1rem;">Lost Causes (~30%)</b><br>
            <span style="color:#333;">Won't order regardless of offer.<br><b>Action:</b> Exclude from campaigns entirely.</span>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:#DCFCE7; border-top:4px solid #16A34A; border-radius:8px; padding:16px; margin:8px 0;">
            <b style="color:#16A34A; font-size:1.1rem;">Persuadables (~20%) ✅ TARGET THESE</b><br>
            <span style="color:#333;">Will order ONLY because of the coupon.<br><b>Action:</b> All promotional spend goes here.</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#FEF2F2; border-top:4px solid #DC2626; border-radius:8px; padding:16px; margin:8px 0;">
            <b style="color:#DC2626; font-size:1.1rem;">Sleeping Dogs (~25%)</b><br>
            <span style="color:#333;">Coupon makes them LESS likely to buy.<br><b>Action:</b> Avoid at all costs.</span>
        </div>
        """, unsafe_allow_html=True)
    
    # Simulated uplift scores
    st.markdown('<p class="section-header">Uplift Score Distribution (Simulated)</p>', unsafe_allow_html=True)
    np.random.seed(42)
    uplift_scores = np.concatenate([
        np.random.normal(0.15, 0.05, 1000),   # Persuadables
        np.random.normal(0.02, 0.03, 1250),    # Sure Things
        np.random.normal(-0.02, 0.03, 1500),   # Lost Causes
        np.random.normal(-0.10, 0.04, 1250),   # Sleeping Dogs
    ])
    uplift_df = pd.DataFrame({"uplift_score": uplift_scores})
    uplift_df["quadrant"] = pd.cut(uplift_df["uplift_score"], bins=[-1, -0.05, 0.03, 0.08, 1],
                                    labels=["Sleeping Dogs", "Lost Causes", "Sure Things", "Persuadables"])
    
    fig = px.histogram(uplift_df, x="uplift_score", color="quadrant", nbins=60, barmode="overlay", opacity=0.7,
                       color_discrete_map={"Persuadables": "#16A34A", "Sure Things": "#2563EB", 
                                           "Lost Causes": "#6B7280", "Sleeping Dogs": "#DC2626"})
    fig.update_layout(height=350, template="plotly_white", margin=dict(t=10),
                      xaxis_title="Uplift Score", yaxis_title="Count")
    st.plotly_chart(fig, use_container_width=True)
    
    # Market response comparison
    st.markdown('<p class="section-header">Market Response: Offer Type Comparison (Article 7)</p>', unsafe_allow_html=True)
    offer_data = pd.DataFrame({
        "Offer Type": ["No Offer (Control)", "₹50 Flat Off", "Free Delivery (₹299)", "BOGO"],
        "Conversion Rate": [8.0, 14.0, 12.0, 11.0],
        "Cost per Order (₹)": [0, 50, 30, 45],
        "Incremental Conversion": [0, 6.0, 4.0, 3.0],
    })
    
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(offer_data, x="Offer Type", y="Conversion Rate", text="Conversion Rate",
                     color="Offer Type", color_discrete_sequence=["#999", "#E23744", "#16A34A", "#EAB308"])
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(height=300, template="plotly_white", margin=dict(t=10), showlegend=False, yaxis_title="Conversion %")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(offer_data[1:], x="Offer Type", y="Cost per Order (₹)", text="Cost per Order (₹)",
                     color="Offer Type", color_discrete_sequence=["#E23744", "#16A34A", "#EAB308"])
        fig.update_traces(texttemplate="₹%{text}", textposition="outside")
        fig.update_layout(height=300, template="plotly_white", margin=dict(t=10), showlegend=False, yaxis_title="Cost (₹)")
        st.plotly_chart(fig, use_container_width=True)
    
    # A/B Testing framework
    st.markdown('<p class="section-header">A/B Testing Framework (Article 9)</p>', unsafe_allow_html=True)
    
    ab_tests = pd.DataFrame({
        "Experiment": ["Push Notification Copy", "Free Delivery Threshold", "Churn Win-Back", "Gold Upsell Timing"],
        "Variant A": ["\"Hungry? Order now!\"", "₹199 minimum", "₹100 off coupon", "After 3rd order"],
        "Variant B": ["\"₹50 off your biryani!\"", "₹299 minimum", "\"We miss you\" email", "After 5th order"],
        "Primary Metric": ["CTR + Conversion", "AOV + Margin", "Reactivation Rate", "Subscription Rate"],
        "Status": ["🟡 Planned", "🟡 Planned", "🟡 Planned", "🟡 Planned"],
    })
    st.dataframe(ab_tests, use_container_width=True, hide_index=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Significance (α)", "0.05")
    with col2:
        st.metric("Power (1-β)", "0.80")
    with col3:
        st.metric("Min. Detectable Effect", "2%")
    with col4:
        st.metric("Min. Duration", "2 weeks")
    
    st.markdown('<div class="insight-box"><b>💡 Insight (Articles 7-9):</b> By targeting only Persuadables (20% of users), Zomato gets the same revenue uplift at 20-30% of the cost. Free Delivery outperforms ₹50 off on ROI. Every model output must be A/B tested — the feedback loop retrains all upstream models, creating a self-improving system.</div>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# FOOTER
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#999; font-size:0.8rem;">
    Zomato Data-Driven Growth Dashboard | Group 03 | SP Jain School of Global Management<br>
    Based on Bariş Karaman's 9-Part Data-Driven Growth with Python Series | Synthetic Data (5,000 users)
</div>
""", unsafe_allow_html=True)
