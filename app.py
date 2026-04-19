import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import time

st.set_page_config(page_title="Digital Twin Scaling Predictor", layout="wide", initial_sidebar_state="expanded")

@st.cache_resource
def load_models():
    model = joblib.load("model.pkl")
    imputer = joblib.load("imputer.pkl")
    feature_cols = joblib.load("feature_columns.pkl")
    return model, imputer, feature_cols

try:
    model, imputer, feature_cols = load_models()
except FileNotFoundError:
    st.error("Model artifacts not found. Please run train_model.py first.")
    st.stop()

@st.cache_data
def get_median_values():
    df_base = pd.read_csv("water-treatment.data", names=["Date"] + feature_cols, na_values="?")
    df_base = df_base.drop(columns=["Date"])
    return df_base.median()

median_vals = get_median_values()

# Initialize session state for telemetry history
if 'history' not in st.session_state:
    st.session_state['history'] = pd.DataFrame(columns=['Time', 'PH-E', 'COND-E', 'SS-E', 'Risk_Score'])
    st.session_state['start_time'] = time.time()

st.title("Water Treatment Digital Twin: Scaling Predictor")
st.markdown("Simulate and predict operational scaling risks in real-time based on water quality parameters. Interface optimized for monitoring.")

# Sidebar Controls
st.sidebar.header("System Controls (Digital Twin)")
ph_val = st.sidebar.slider("Input pH (PH-E)", min_value=6.0, max_value=10.0, value=float(median_vals['PH-E']), step=0.1)
cond_val = st.sidebar.slider("Input Conductivity (COND-E)", min_value=500, max_value=3000, value=int(median_vals['COND-E']), step=10)
ss_val = st.sidebar.slider("Suspended Solids (SS-E)", min_value=10, max_value=1000, value=int(median_vals['SS-E']), step=10)
dqo_val = st.sidebar.slider("Chemical Oxygen Demand (DQO-E)", min_value=100, max_value=1500, value=int(median_vals['DQO-E']), step=10)

st.sidebar.markdown("---")
# Real time simulation toggle
simulate = st.sidebar.checkbox("Start Real-Time Random Simulation", value=False)

if simulate:
    ph_val += np.random.normal(0, 0.05)
    cond_val += np.random.normal(0, 15)
    ss_val += np.random.normal(0, 5)

# Create input row
input_dict = median_vals.to_dict()
input_dict['PH-E'] = ph_val
input_dict['COND-E'] = cond_val
input_dict['SS-E'] = ss_val
input_dict['DQO-E'] = dqo_val

input_df = pd.DataFrame([input_dict], columns=feature_cols)

# Predict
input_imputed = pd.DataFrame(imputer.transform(input_df), columns=feature_cols)
prediction = model.predict(input_imputed)[0]
probas = model.predict_proba(input_imputed)[0]
classes = list(model.classes_)

# Risk score calculation for plotting (0: Low, 1: Medium, 2: High) - fallback if labels differ
risk_map = {'Low': 0, 'Medium': 1, 'High': 2}
current_risk_score = risk_map.get(prediction, 0)

# Update History
current_time = time.time() - st.session_state['start_time']
new_row = pd.DataFrame({'Time': [current_time], 'PH-E': [ph_val], 'COND-E': [cond_val], 'SS-E': [ss_val], 'Risk_Score': [current_risk_score]})
st.session_state['history'] = pd.concat([st.session_state['history'], new_row], ignore_index=True)

# Keep only last 50 points
if len(st.session_state['history']) > 50:
    st.session_state['history'] = st.session_state['history'].iloc[-50:]

# Display KPIs
st.subheader("Real-Time Telemetry")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current pH", f"{ph_val:.2f}")
col2.metric("Conductivity", f"{cond_val:.0f} µS/cm")
col3.metric("Suspended Solids", f"{ss_val:.0f} mg/L")
col4.metric("Chemical Oxygen Demand", f"{dqo_val:.0f} mg/L")

st.markdown("---")

# Main Dashboard layout
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Predicted Scaling Risk")
    if prediction == 'High':
        st.error(f"HIGH RISK of Scaling Detected! Please review chemical dosing.")
    elif prediction == 'Medium':
        st.warning(f"MEDIUM RISK. System borders threshold. Monitor parameters.")
    else:
        st.info(f"LOW RISK. System operations are stable.")
    
    st.markdown("### Risk Probability Distribution")
    # Use blue shades for probabilities to match aesthetic
    colors = ['#1f77b4', '#0055ff', '#002244']
    fig_prob = go.Figure(data=[go.Bar(x=classes, y=probas, marker_color=colors, text=[f"{p*100:.1f}%" for p in probas], textposition='auto')])
    fig_prob.update_layout(yaxis_range=[0, 1], margin=dict(t=20, b=20, l=20, r=20), height=300, template="plotly_dark", plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig_prob, use_container_width=True)

with col_right:
    st.subheader("Telemetry History")
    hist = st.session_state['history']
    
    from plotly.subplots import make_subplots
    fig_hist = make_subplots(specs=[[{"secondary_y": True}]])
    
    fig_hist.add_trace(
        go.Scatter(x=hist['Time'], y=hist['PH-E'], name="pH", line=dict(color='#00d4ff', width=2)),
        secondary_y=False,
    )
    
    fig_hist.add_trace(
        go.Scatter(x=hist['Time'], y=hist['COND-E'], name="Conductivity", line=dict(color='#0055ff', width=2)),
        secondary_y=True,
    )
    
    fig_hist.update_layout(
        template="plotly_dark", 
        margin=dict(t=20, b=20, l=20, r=20), 
        height=400,
        plot_bgcolor='rgba(0,0,0,0)', 
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig_hist.update_yaxes(title_text="pH Value", secondary_y=False)
    fig_hist.update_yaxes(title_text="Conductivity (µS/cm)", secondary_y=True)
    st.plotly_chart(fig_hist, use_container_width=True)

st.sidebar.info("Adjust the sliders above to act as the simulation layer for the Digital Twin. The Random Forest model running underneath correlates these operational conditions with historical fault characteristics to classify immediate scaling risk.")

if simulate:
    time.sleep(1)
    st.rerun()
