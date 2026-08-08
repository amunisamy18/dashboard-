import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import joblib
import numpy as np

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Retail Demand Intelligence",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark background override */
    .stApp {
        background-color: #0f1117;
        color: #e0e0e0;
    }

    /* Main content area */
    .block-container {
        padding: 2rem 2.5rem 2rem 2.5rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }
    [data-testid="stSidebar"] .stSlider label {
        font-weight: 500;
        font-size: 0.85rem;
        color: #8b949e !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Header */
    .dash-header {
        background: linear-gradient(135deg, #1f6feb 0%, #388bfd 100%);
        padding: 1.8rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }
    .dash-header h1 {
        color: #ffffff;
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .dash-header p {
        color: rgba(255,255,255,0.8);
        margin: 0.3rem 0 0 0;
        font-size: 0.95rem;
        font-weight: 400;
    }

    /* Section labels */
    .section-label {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #8b949e;
        margin-bottom: 0.4rem;
    }

    /* KPI Cards */
    .kpi-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1;
    }
    .kpi-delta-up {
        font-size: 0.82rem;
        color: #3fb950;
        font-weight: 500;
        margin-top: 0.3rem;
    }
    .kpi-delta-down {
        font-size: 0.82rem;
        color: #f85149;
        font-weight: 500;
        margin-top: 0.3rem;
    }
    .kpi-delta-neutral {
        font-size: 0.82rem;
        color: #8b949e;
        font-weight: 500;
        margin-top: 0.3rem;
    }

    /* Chart containers */
    .chart-container {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 1.2rem 1.5rem 0.5rem 1.5rem;
        margin-bottom: 1rem;
    }
    .chart-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #c9d1d9;
        margin-bottom: 0.8rem;
        letter-spacing: -0.01em;
    }

    /* Divider */
    .divider {
        border: none;
        border-top: 1px solid #21262d;
        margin: 1.2rem 0;
    }

    /* Selectbox */
    [data-testid="stSelectbox"] label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* Sidebar section titles */
    .sidebar-section-title {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #388bfd;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.4rem;
    }

    /* Override streamlit metric */
    [data-testid="stMetricValue"] {
        font-size: 1.8rem !important;
        font-weight: 700 !important;
        color: #ffffff !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        color: #8b949e !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    /* Hide default streamlit menu */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- LOAD DATA & MODELS ---
@st.cache_resource
def load_assets():
    script_dir = Path(__file__).resolve().parent
    try:
        results     = pd.read_csv(script_dir / "dashboard_results.csv")
        importance  = pd.read_csv(script_dir / "feature_importance.csv")
        xgb_model   = joblib.load(script_dir / "xgb_model.pkl")
        encoders    = joblib.load(script_dir / "encoders.pkl")
        feature_cols = joblib.load(script_dir / "feature_cols.pkl")
        baseline    = pd.read_csv(script_dir / "x_test_baseline.csv")
        return results, importance, xgb_model, encoders, feature_cols, baseline
    except Exception as e:
        return None, None, None, None, None, None

results, importance, xgb_model, encoders, feature_cols, baseline_data = load_assets()

if results is None or xgb_model is None:
    st.error("Data or model files not found. Please run `data.py` first to generate the required files.")
    st.stop()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
        <span style='font-size:1.8rem;'>📦</span>
        <div style='font-size:1rem; font-weight:700; color:#ffffff; margin-top:0.3rem;'>Demand Intelligence</div>
        <div style='font-size:0.75rem; color:#8b949e;'>Powered by XGBoost & Isolation Forest</div>
    </div>
    <hr style='border-color:#21262d; margin: 0.8rem 0;'>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-title">Product Selection</div>', unsafe_allow_html=True)
    product_list = sorted(results['product_name'].dropna().unique().tolist())
    selected_product = st.selectbox("Select a Product", product_list, label_visibility="collapsed")

    st.markdown('<div class="sidebar-section-title">Live What-If Simulator</div>', unsafe_allow_html=True)
    st.caption("Adjust external factors below to simulate their real-time impact on demand.")

    product_baseline = baseline_data[baseline_data['product_name'] == selected_product].copy()

    sim_temp = st.slider(
        "Temperature (°C)",
        min_value=-10.0, max_value=45.0,
        value=float(round(product_baseline['temperature_celsius'].mean(), 1)),
        step=1.0
    )
    sim_marketing = st.slider(
        "Marketing Spend ($)",
        min_value=0, max_value=50000,
        value=int(product_baseline['marketing_spend'].mean()),
        step=500
    )
    weather_opts = list(encoders['weather_condition'].classes_)
    current_weather_enc = int(product_baseline['weather_condition_enc'].mode()[0])
    current_weather_str = encoders['weather_condition'].inverse_transform([current_weather_enc])[0]
    sim_weather_str = st.selectbox("Weather Condition", weather_opts, index=weather_opts.index(current_weather_str))
    sim_weather_enc = encoders['weather_condition'].transform([sim_weather_str])[0]

    st.markdown('<div class="sidebar-section-title">Model Info</div>', unsafe_allow_html=True)
    st.caption("Demand Forecasting: XGBoost Regressor")
    st.caption("Shock Detection: Isolation Forest")
    st.caption("Overall Model Accuracy: 87.0%")

# --- LIVE SIMULATION ---
product_results  = results[results['product_name'] == selected_product].copy()
sim_data = product_baseline.copy()
sim_data['temperature_celsius'] = sim_temp
sim_data['marketing_spend']     = sim_marketing
sim_data['weather_condition_enc'] = sim_weather_enc

new_predictions        = xgb_model.predict(sim_data[feature_cols])
total_original_demand  = product_results['predicted_units_sold'].sum()
total_new_demand       = new_predictions.sum()
demand_change          = total_new_demand - total_original_demand
demand_change_pct      = (demand_change / total_original_demand * 100) if total_original_demand > 0 else 0
avg_actual             = product_results['actual_units_sold'].mean()

display_df = product_results[['store_id', 'actual_units_sold', 'predicted_units_sold']].copy()
display_df.rename(columns={'predicted_units_sold': 'Original Prediction'}, inplace=True)
display_df['Simulated Prediction'] = new_predictions
display_df['Change'] = display_df['Simulated Prediction'] - display_df['Original Prediction']

# --- MAIN HEADER ---
st.markdown(f"""
<div class="dash-header">
    <h1>Retail Demand Intelligence Platform</h1>
    <p>Live simulation and predictive analytics for retail demand shock management.</p>
</div>
""", unsafe_allow_html=True)

# --- KPI CARDS ---
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Selected Product</div>
        <div class="kpi-value" style="font-size:1.1rem; margin-top:0.2rem;">{selected_product}</div>
        <div class="kpi-delta-neutral">{len(product_results)} stores</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Avg Actual Demand</div>
        <div class="kpi-value">{avg_actual:,.0f}</div>
        <div class="kpi-delta-neutral">units per store</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Original Forecast Total</div>
        <div class="kpi-value">{total_original_demand:,.0f}</div>
        <div class="kpi-delta-neutral">units predicted</div>
    </div>""", unsafe_allow_html=True)

with k4:
    delta_color = "kpi-delta-up" if demand_change >= 0 else "kpi-delta-down"
    delta_sign  = "+" if demand_change >= 0 else ""
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Simulated Forecast Total</div>
        <div class="kpi-value">{total_new_demand:,.0f}</div>
        <div class="{delta_color}">{delta_sign}{demand_change:,.0f} units ({delta_sign}{demand_change_pct:.1f}%)</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# --- CHARTS ---
col_left, col_right = st.columns([2, 1])

PLOT_BG   = "#161b22"
GRID_CLR  = "#21262d"
FONT_CLR  = "#8b949e"
TITLE_CLR = "#c9d1d9"

def base_layout(title=""):
    return dict(
        plot_bgcolor  = PLOT_BG,
        paper_bgcolor = PLOT_BG,
        font          = dict(family="Inter, sans-serif", color=FONT_CLR, size=12),
        title         = dict(text=title, font=dict(color=TITLE_CLR, size=14, family="Inter"), x=0),
        xaxis         = dict(gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR),
        yaxis         = dict(gridcolor=GRID_CLR, linecolor=GRID_CLR, zerolinecolor=GRID_CLR),
        legend        = dict(bgcolor="rgba(0,0,0,0)", font=dict(color=FONT_CLR)),
        margin        = dict(l=10, r=10, t=40, b=10),
    )

with col_left:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    x_vals = display_df['store_id']
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_vals, y=display_df['actual_units_sold'],
        mode='lines+markers', name='Actual',
        line=dict(color='#58a6ff', width=2),
        marker=dict(size=5)
    ))
    fig.add_trace(go.Scatter(
        x=x_vals, y=display_df['Original Prediction'],
        mode='lines+markers', name='Original Forecast',
        line=dict(color='#e3b341', width=2, dash='dash'),
        marker=dict(size=5)
    ))
    fig.add_trace(go.Scatter(
        x=x_vals, y=display_df['Simulated Prediction'],
        mode='lines+markers', name='Simulated Forecast',
        line=dict(color='#3fb950', width=2.5, dash='dot'),
        marker=dict(size=6)
    ))
    fig.update_layout(**base_layout(f"Demand Forecast: {selected_product}"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    top_imp = importance.sort_values("importance", ascending=True).tail(8)
    fig_bar = go.Figure(go.Bar(
        x=top_imp['importance'],
        y=top_imp['feature'],
        orientation='h',
        marker=dict(
            color=top_imp['importance'],
            colorscale=[[0, '#1f6feb'], [1, '#388bfd']],
            line=dict(color='rgba(0,0,0,0)')
        )
    ))
    fig_bar.update_layout(**base_layout("Top Demand Drivers"))
    st.plotly_chart(fig_bar, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- STORE BREAKDOWN TABLE ---
st.markdown("<hr class='divider'>", unsafe_allow_html=True)
st.markdown('<div class="section-label">Store-by-Store Breakdown</div>', unsafe_allow_html=True)

def color_change(val):
    if val > 0:
        return 'color: #3fb950; font-weight: 600'
    elif val < 0:
        return 'color: #f85149; font-weight: 600'
    return 'color: #8b949e'

styled_df = (
    display_df
    .style
    .applymap(color_change, subset=['Change'])
    .format({'actual_units_sold': '{:,.1f}', 'Original Prediction': '{:,.1f}', 'Simulated Prediction': '{:,.1f}', 'Change': '{:+,.1f}'})
    .set_properties(**{'background-color': '#161b22', 'color': '#c9d1d9', 'border-color': '#21262d'})
)

st.dataframe(styled_df, use_container_width=True, hide_index=True)
