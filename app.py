import streamlit as st
import pandas as pd
import numpy as np
import math
import joblib
import tensorflow as tf
import xgboost as xgb
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG & MODERN GLASSMORPHISM CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="VoltGrid AI | India EV Demand & Queue Navigator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://googleapis.com');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Deep cyber-slate background with subtle radial emerald/cyan glow */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f292e 0%, #090d16 45%, #060911 100%);
        color: #f8fafc;
    }

    /* Sidebar glass panel */
    section[data-testid="stSidebar"] {
        background: rgba(13, 19, 33, 0.88);
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }

    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(14, 165, 233, 0.14) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        background: linear-gradient(90deg, #34d399, #38bdf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 4px;
    }
    .live-pill {
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid #10b981;
        color: #34d399;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
    }

    /* Glassmorphism KPI Cards */
    .kpi-card {
        background: rgba(15, 23, 42, 0.72);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 16px 18px;
        min-height: 126px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.55);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-main {
        font-size: 1.28rem;
        font-weight: 800;
        color: #f8fafc;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin: 6px 0;
    }
    .kpi-foot {
        font-size: 0.8rem;
        color: #38bdf8;
        font-weight: 500;
    }

    /* Smart Advisor Alert Box */
    .advisor-box {
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.15), rgba(6, 182, 212, 0.08));
        border-left: 4px solid #10b981;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 12px 0 18px 0;
        font-size: 0.9rem;
        color: #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. LOAD DATA & SAVED HYBRID MODELS (CACHED)
# ---------------------------------------------------------
def acc(y_true, y_pred):
    return tf.reduce_mean(tf.cast(tf.abs(y_true - y_pred) <= 0.03, tf.float32))

@st.cache_resource
def load_assets():
    df = pd.read_csv("dataset/ev_clean_dataset.csv")
    df["station_id"] = df.index

    if (df["access"] == 10).sum() == 0:
        acc_str = df["access"].astype(str).str.lower()
        if acc_str.str.contains("public").any():
            df["access"] = np.where(acc_str.str.contains("public"), 10, 0)
        else:
            df["access"] = 10

    lstm_model = tf.keras.models.load_model("models/hybrid_lstm_model.keras", custom_objects={"acc": acc})
    xgb_demand = xgb.XGBRegressor()
    xgb_demand.load_model("models/xgb_demand_model.json")
    xgb_wait = xgb.XGBRegressor()
    xgb_wait.load_model("models/xgb_wait_model.json")

    feat_scaler = joblib.load("models/lstm_feat_scaler.joblib")
    target_scaler = joblib.load("models/lstm_target_scaler.joblib")
    return df, lstm_model, xgb_demand, xgb_wait, feat_scaler, target_scaler

df, lstm_model, xgb_demand, xgb_wait, feat_scaler, target_scaler = load_assets()

# ---------------------------------------------------------
# 3. INFERENCE & QUEUING HELPERS
# ---------------------------------------------------------
def haversine_km(lat1, lon1, lat2_arr, lon2_arr):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2_arr)
    dphi = np.radians(lat2_arr - lat1)
    dlambda = np.radians(lon2_arr - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def mmc_wait_mins(lam, mu, c):
    c = max(int(c), 1)
    mu = max(float(mu), 0.2)
    rho = min(max(lam, 0.0) / (c * mu), 0.96)
    a = rho * c
    sum_terms = sum((a ** k) / math.factorial(k) for k in range(c))
    last_term = ((a ** c) / math.factorial(c)) * (1.0 / (1.0 - rho))
    p_wait = last_term / (sum_terms + last_term)
    return round((p_wait / (c * mu * (1.0 - rho))) * 60.0, 2)

def generate_24h_context(station_row, target_hour, is_weekend):
    c = int(station_row["n_points"])
    kw = float(station_row["max_power_kw"])
    avg_kwh = 25.0 if (station_row["has_ccs2"] == 1 or station_row["dc_points"] > 0) else 6.0
    mu = kw / avg_kwh
    price_factor = 15.0 / max(float(station_row["price_per_kwh"]), 5.0)
    wknd_mult = 1.12 if is_weekend else 1.0

    seq_hours = [(target_hour - 48 + i) % 24 for i in range(49)]
    demands, waits = [], []
    for h in seq_hours:
        diurnal = (0.25 + 0.55 * np.exp(-((h - 19) ** 2) / 10.0) + 0.30 * np.exp(-((h - 10) ** 2) / 8.0)) * wknd_mult
        lam = c * mu * diurnal * price_factor
        demands.append(min(lam, c * mu) * avg_kwh)
        waits.append(mmc_wait_mins(lam, mu, c))

    hist_hours = seq_hours[24:48]
    raw_seq = np.column_stack([
        demands[24:48],
        waits[24:48],
        np.sin(2 * np.pi * np.array(hist_hours) / 24.0),
        np.cos(2 * np.pi * np.array(hist_hours) / 24.0),
        np.full(24, float(is_weekend))
    ])
    scaled_seq = feat_scaler.transform(raw_seq).reshape(1, 24, 5)
    lags = {
        "demand_lag_1h": demands[47],
        "demand_lag_24h": demands[24],
        "demand_roll_6h": np.mean(demands[42:48]),
        "wait_lag_1h": waits[47],
        "wait_lag_24h": waits[24],
        "wait_roll_6h": np.mean(waits[42:48]),
    }
    return scaled_seq, lags

def predict_stations_hybrid(candidates_df, target_hour, day_of_week, kwh_needed=20.0):
    is_weekend = 1 if day_of_week >= 5 else 0
    seqs, lag_rows = [], []
    for _, row in candidates_df.iterrows():
        s, l = generate_24h_context(row, target_hour, is_weekend)
        seqs.append(s[0])
        lag_rows.append(l)

    X_lstm = np.array(seqs, dtype=np.float32)
    lstm_preds = target_scaler.inverse_transform(lstm_model.predict(X_lstm, verbose=0))

    feat_df = candidates_df.copy().reset_index(drop=True)
    lags_df = pd.DataFrame(lag_rows)
    for col in lags_df.columns:
        feat_df[col] = lags_df[col].values

    feat_df["lstm_demand_pred"] = lstm_preds[:, 0]
    feat_df["lstm_wait_pred"] = lstm_preds[:, 1]
    feat_df["hour"] = target_hour
    feat_df["dayofweek"] = day_of_week
    feat_df["is_weekend"] = is_weekend
    feat_df["station_cap_kwh"] = np.maximum(feat_df["n_points"] * feat_df["max_power_kw"], 1.0)

    demand_cols = [
        "lstm_demand_pred", "n_points", "dc_points", "ac_points",
        "max_power_kw", "price_per_kwh", "has_ccs2", "has_3pin",
        "hour", "dayofweek", "is_weekend",
        "demand_lag_1h", "demand_lag_24h", "demand_roll_6h"
    ]
    feat_df["pred_demand_kwh"] = np.clip(xgb_demand.predict(feat_df[demand_cols]), 0, None)
    feat_df["pred_utilization"] = feat_df["pred_demand_kwh"] / feat_df["station_cap_kwh"]

    wait_cols = [
        "lstm_wait_pred", "pred_demand_kwh", "pred_utilization",
        "n_points", "dc_points", "max_power_kw", "price_per_kwh",
        "hour", "dayofweek", "is_weekend",
        "wait_lag_1h", "wait_lag_24h", "wait_roll_6h"
    ]
    feat_df["pred_wait_mins"] = np.clip(xgb_wait.predict(feat_df[wait_cols]), 0, None)

    # Personal EV charging calculations
    feat_df["drive_mins"] = np.round((feat_df["distance_km"] / 28.0) * 60.0, 1)
    feat_df["charge_mins"] = np.round((kwh_needed / np.maximum(feat_df["max_power_kw"], 3.0)) * 60.0, 0)
    feat_df["est_cost_inr"] = np.round(kwh_needed * feat_df["price_per_kwh"], 0)
    feat_df["total_delay_mins"] = np.round(feat_df["drive_mins"] + feat_df["pred_wait_mins"], 1)
    return feat_df.sort_values("total_delay_mins").reset_index(drop=True)

# ---------------------------------------------------------
# 4. SIDEBAR: EV VEHICLE PROFILE, GPS & TRIP CONTROLS
# ---------------------------------------------------------
st.sidebar.markdown("## ⚡ ChargeSmart — EV Queue & Station Finder")

# A. EV Vehicle & Battery Selector
EV_MODELS = {
    # --- TATA MOTORS (CARS & SUVs) ---
    "Tata Tiago EV MR (19.2 kWh • CCS2)": {"cap": 19.2, "plug": "CCS2", "kw": 25},
    "Tata Tiago EV LR (24 kWh • CCS2)": {"cap": 24.0, "plug": "CCS2", "kw": 25},
    "Tata Tigor EV (26 kWh • CCS2)": {"cap": 26.0, "plug": "CCS2", "kw": 25},
    "Tata Punch EV MR (30 kWh • CCS2)": {"cap": 30.0, "plug": "CCS2", "kw": 50},
    "Tata Punch EV LR (40 kWh • CCS2)": {"cap": 40.0, "plug": "CCS2", "kw": 50},
    "Tata Nexon EV MR (30 kWh • CCS2)": {"cap": 30.0, "plug": "CCS2", "kw": 30},
    "Tata Nexon EV LR (45 kWh • CCS2)": {"cap": 45.0, "plug": "CCS2", "kw": 50},
    "Tata Curvv EV (55 kWh • CCS2)": {"cap": 55.0, "plug": "CCS2", "kw": 70},
    "Tata Harrier EV 65 (65 kWh • CCS2)": {"cap": 65.0, "plug": "CCS2", "kw": 120},
    "Tata Harrier EV 75 (75 kWh • CCS2)": {"cap": 75.0, "plug": "CCS2", "kw": 120},
    "Tata Sierra EV 63 (63 kWh • CCS2)": {"cap": 63.0, "plug": "CCS2", "kw": 120},
    "Tata Sierra EV 75 (75 kWh • CCS2)": {"cap": 75.0, "plug": "CCS2", "kw": 120},

    # --- MAHINDRA ELECTRIC ---
    "Mahindra XUV400 EC (34.5 kWh • CCS2)": {"cap": 34.5, "plug": "CCS2", "kw": 50},
    "Mahindra XUV400 EL (39.4 kWh • CCS2)": {"cap": 39.4, "plug": "CCS2", "kw": 50},
    "Mahindra BE 6 59 (59 kWh • CCS2)": {"cap": 59.0, "plug": "CCS2", "kw": 140},
    "Mahindra BE 6 79 (79 kWh • CCS2)": {"cap": 79.0, "plug": "CCS2", "kw": 175},
    "Mahindra XEV 9e 59 (59 kWh • CCS2)": {"cap": 59.0, "plug": "CCS2", "kw": 140},
    "Mahindra XEV 9e 79 (79 kWh • CCS2)": {"cap": 79.0, "plug": "CCS2", "kw": 175},
    "Mahindra XEV 9S 70 (70 kWh • CCS2)": {"cap": 70.0, "plug": "CCS2", "kw": 160},

    # --- JSW MG MOTOR ---
    "MG Comet EV (17.3 kWh • Type 2)": {"cap": 17.3, "plug": "Type 2", "kw": 3.3},
    "MG Windsor EV (38 kWh • CCS2)": {"cap": 38.0, "plug": "CCS2", "kw": 45},
    "MG Windsor EV Pro (52.9 kWh • CCS2)": {"cap": 52.9, "plug": "CCS2", "kw": 60},
    "MG ZS EV (50.3 kWh • CCS2)": {"cap": 50.3, "plug": "CCS2", "kw": 50},
    "MG Cyberster (77 kWh • CCS2)": {"cap": 77.0, "plug": "CCS2", "kw": 144},
    "MG M9 MPV (90 kWh • CCS2)": {"cap": 90.0, "plug": "CCS2", "kw": 120},

    # --- MARUTI, HYUNDAI, KIA & HONDA ---
    "Maruti e Vitara 49 (49 kWh • CCS2)": {"cap": 49.0, "plug": "CCS2", "kw": 70},
    "Maruti e Vitara 61 (61 kWh • CCS2)": {"cap": 61.0, "plug": "CCS2", "kw": 70},
    "Hyundai Creta EV 42 (42 kWh • CCS2)": {"cap": 42.0, "plug": "CCS2", "kw": 50},
    "Hyundai Creta EV 51 (51.4 kWh • CCS2)": {"cap": 51.4, "plug": "CCS2", "kw": 50},
    "Hyundai Ioniq 5 (72.6 kWh • CCS2)": {"cap": 72.6, "plug": "CCS2", "kw": 350},
    "Kia Syros EV (51.4 kWh • CCS2)": {"cap": 51.4, "plug": "CCS2", "kw": 50},
    "Kia Carens Clavis EV (51.4 kWh • CCS2)": {"cap": 51.4, "plug": "CCS2", "kw": 50},
    "Kia EV6 (84 kWh • CCS2)": {"cap": 84.0, "plug": "CCS2", "kw": 350},
    "Honda Alpha EV (51.3 kWh • CCS2)": {"cap": 51.3, "plug": "CCS2", "kw": 70},

    # --- BYD, VINFAST, CITROEN & TESLA ---
    "Citroen eC3 (29.2 kWh • CCS2)": {"cap": 29.2, "plug": "CCS2", "kw": 30},
    "BYD Atto 3 (60.48 kWh • CCS2)": {"cap": 60.48, "plug": "CCS2", "kw": 80},
    "BYD eMax 7 (71.8 kWh • CCS2)": {"cap": 71.8, "plug": "CCS2", "kw": 115},
    "BYD Seal (82.5 kWh • CCS2)": {"cap": 82.5, "plug": "CCS2", "kw": 150},
    "BYD Sealion 7 (82.56 kWh • CCS2)": {"cap": 82.56, "plug": "CCS2", "kw": 150},
    "VinFast VF6 (59.6 kWh • CCS2)": {"cap": 59.6, "plug": "CCS2", "kw": 90},
    "VinFast VF7 (70.8 kWh • CCS2)": {"cap": 70.8, "plug": "CCS2", "kw": 110},
    "Tesla Model Y RWD (60 kWh • CCS2)": {"cap": 60.0, "plug": "CCS2", "kw": 175},

    # --- LUXURY EVs (BMW, MERCEDES, VOLVO, AUDI) ---
    "BMW iX1 LWB (66.4 kWh • CCS2)": {"cap": 66.4, "plug": "CCS2", "kw": 130},
    "BMW i4 eDrive35 (70.2 kWh • CCS2)": {"cap": 70.2, "plug": "CCS2", "kw": 180},
    "Volvo EX30 (69 kWh • CCS2)": {"cap": 69.0, "plug": "CCS2", "kw": 153},
    "Audi Q6 e-tron (100 kWh • CCS2)": {"cap": 100.0, "plug": "CCS2", "kw": 270},
    "Mercedes EQS (118 kWh • CCS2)": {"cap": 118.0, "plug": "CCS2", "kw": 200},

    # --- ELECTRIC TWO-WHEELERS (SCOOTERS & BIKES) ---
    "Ather 450X (3.7 kWh • LECCS)": {"cap": 3.7, "plug": "LECCS", "kw": 3.0},
    "Ather Rizta Z (3.7 kWh • LECCS)": {"cap": 3.7, "plug": "LECCS", "kw": 3.0},
    "Ola S1 Pro Gen 3 (4.0 kWh • Hyper)": {"cap": 4.0, "plug": "Ola Hyper", "kw": 3.0},
    "Ola S1 Pro+ (5.2 kWh • Hyper)": {"cap": 5.2, "plug": "Ola Hyper", "kw": 3.0},
    "TVS iQube 3.5 (3.5 kWh • 3-Pin)": {"cap": 3.5, "plug": "3-Pin", "kw": 1.5},
    "TVS iQube ST (5.3 kWh • 3-Pin)": {"cap": 5.3, "plug": "3-Pin", "kw": 1.5},
    "Bajaj Chetak 3501 (3.5 kWh • 3-Pin)": {"cap": 3.5, "plug": "3-Pin", "kw": 1.5},
    "Hero Vida V2 Pro (3.94 kWh • LECCS)": {"cap": 3.94, "plug": "LECCS", "kw": 3.0},
    "River Indie (4.0 kWh • 3-Pin)": {"cap": 4.0, "plug": "3-Pin", "kw": 1.5},
    "Simple One (5.0 kWh • 3-Pin)": {"cap": 5.0, "plug": "3-Pin", "kw": 2.0},
    "Revolt RV400 (3.24 kWh • 3-Pin)": {"cap": 3.24, "plug": "3-Pin", "kw": 1.5},
    "Ultraviolette F77/X47 (10.3 kWh • Type 2)": {"cap": 10.3, "plug": "Type 2", "kw": 6.6},

    # --- CUSTOM / UNIVERSAL ---
    "Any EV / Custom Filter": {"cap": 40.0, "plug": "All", "kw": 50},
}

selected_ev = st.sidebar.selectbox(
    "Your EV Model",
    options=EV_MODELS.keys(),  # keep your existing options variable
    index=None,
    placeholder="Type the EV model"
)

ev_spec = EV_MODELS.get(selected_ev, next(iter(EV_MODELS.values())))


soc_range = st.sidebar.slider("🔋 Battery Charge Target (%)", min_value=10, max_value=100, value=(20, 80))
kwh_needed = max(ev_spec["cap"] * ((soc_range[1] - soc_range[0]) / 100.0), 1.0)
st.sidebar.caption(f"Energy needed: **{kwh_needed:.1f} kWh** ({soc_range[0]}% → {soc_range[1]}%)")

st.sidebar.markdown("---")

# B. Location Input (Live GPS or All Dataset Cities)
loc_mode = st.sidebar.radio("📍 GPS Source", ["Select City / Coordinates", "Live Browser GPS"], horizontal=True)

city_coords = (
    df.groupby("city", as_index=False)
    .agg(lat=("lat", "mean"), lng=("lng", "mean"), count=("station_id", "count"))
    .sort_values("count", ascending=False)
)
all_cities = city_coords["city"].tolist()
default_city_idx = all_cities.index("New Delhi") if "New Delhi" in all_cities else 0

if loc_mode == "Live Browser GPS":
    gps_data = get_geolocation()
    if gps_data and "coords" in gps_data:
        user_lat = gps_data["coords"]["latitude"]
        user_lng = gps_data["coords"]["longitude"]
        st.sidebar.success(f"GPS Locked: {user_lat:.4f}, {user_lng:.4f}")
    else:
        st.sidebar.warning("Allow browser location permission or use City selector.")
        user_lat, user_lng = 28.6315, 77.2167
else:
    chosen_city = st.sidebar.selectbox("🏙️ Search Any Indian City", all_cities, index=default_city_idx)
    c_row = city_coords[city_coords["city"] == chosen_city].iloc[0]
    c_lat, c_lng = st.sidebar.columns(2)
    user_lat = c_lat.number_input("Lat", value=float(c_row["lat"]), format="%.4f")
    user_lng = c_lng.number_input("Lng", value=float(c_row["lng"]), format="%.4f")

# C. Radius, Time & Map Theme
radius_km = st.sidebar.slider("📡 Search Radius (km)", min_value=2, max_value=30, value=10)

from datetime import datetime, timedelta
time_slots = [
    (datetime(2026, 1, 1, 0, 0) + timedelta(minutes=5 * i)).strftime("%I:%M %p")
    for i in range(288)
]
arrival_label = st.sidebar.select_slider(
    "🕒 Arrival Time",
    options=time_slots,
    value="07:00 PM"
)
parsed_arrival = datetime.strptime(arrival_label, "%I:%M %p")
target_hour = parsed_arrival.hour
target_minute = parsed_arrival.minute

day_list = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
day_name = st.sidebar.selectbox("📅 Day of Week", day_list, index=2)
day_idx = day_list.index(day_name)


map_style = st.sidebar.selectbox("🗺️ Map Theme", [ "Classic Street (OpenStreetMap)"])
public_only = st.sidebar.checkbox("Public Chargers Only", value=True)

# ---------------------------------------------------------
# 5. SPATIAL FILTER & REAL-TIME HYBRID PREDICTION
# ---------------------------------------------------------
from datetime import datetime

now_dt = datetime.now()
date_str = now_dt.strftime("%d %b %Y").upper()
time_str = now_dt.strftime("%I:%M %p")

st.markdown(f"""
<div class="hero-banner">
    <div>
        <div class="hero-title">⚡ ChargeSmart — EV Queue & Station Finder</div>
        <div class="hero-sub">Skip the Queue • Real-Time Wait & Demand Forecasts Across 30,601 Indian Stations {len(df):,} Indian Stations</div>
    </div>
    <div class="live-pill">● LIVE FORECAST • {date_str} • {time_str}</div>
</div>
""", unsafe_allow_html=True)

nearby = df.copy()
nearby["distance_km"] = np.round(haversine_km(user_lat, user_lng, nearby["lat"].values, nearby["lng"].values), 2)
nearby = nearby[nearby["distance_km"] <= radius_km]

if public_only:
    nearby = nearby[nearby["access"] == 10]
if ev_spec["plug"] == "CCS2":
    nearby = nearby[nearby["has_ccs2"] == 1]
elif ev_spec["plug"] == "3-Pin":
    nearby = nearby[nearby["has_3pin"] == 1]

if len(nearby) == 0:
    st.warning("No compatible stations found within this radius. Increase the Search Radius or switch EV Model to 'Any EV'.")
    st.stop()

nearby = nearby.nsmallest(25, "distance_km")
ranked_df = predict_stations_hybrid(nearby, target_hour, day_idx, kwh_needed=kwh_needed)
best = ranked_df.iloc[0]

# Traffic classification for #1 station
util_pct = min(float(best["pred_utilization"]) * 100.0, 100.0)
if util_pct < 40:
    traffic_badge, traffic_color = "🟢 Low Traffic", "#34d399"
elif util_pct <= 75:
    traffic_badge, traffic_color = "🟡 Moderate Traffic", "#fbbf24"
else:
    traffic_badge, traffic_color = "🔴 Heavy Traffic", "#f87171"

# Top 4 Glass KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🏆 #1 Recommended Station</div>
        <div class="kpi-main" title="{best['name']}">{best['name']}</div>
        <div class="kpi-foot">Operator: {best['operator']} • {best['distance_km']} km</div>
    </div>""", unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">⏱️ Queue Wait + Drive Time</div>
        <div class="kpi-main">{best['pred_wait_mins']:.1f} min wait</div>
        <div class="kpi-foot">+ {best['drive_mins']:.1f} min drive = {best['total_delay_mins']:.1f} min total</div>
    </div>""", unsafe_allow_html=True)

with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🚦 Station Load & Demand</div>
        <div class="kpi-main" style="color:{traffic_color};">{traffic_badge}</div>
        <div class="kpi-foot">{best['pred_demand_kwh']:.1f} kWh ({util_pct:.0f}% load) at {target_hour:02d}:00</div>
    </div>""", unsafe_allow_html=True)

with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">💳 Est. Bill & Charge Time</div>
        <div class="kpi-main">₹{best['est_cost_inr']:.0f} • {best['charge_mins']:.0f} min</div>
        <div class="kpi-foot">{best['max_power_kw']:.0f} kW ({int(best['n_points'])} pts) @ ₹{best['price_per_kwh']:.1f}/kWh</div>
    </div>""", unsafe_allow_html=True)

# 24-Hour Smart Off-Peak Advisor Scan for #1 Station
hours_24 = list(range(24))
hourly_preds = [predict_stations_hybrid(pd.DataFrame([best]), h, day_idx, kwh_needed=kwh_needed).iloc[0] for h in hours_24]
best_offpeak = min(hourly_preds, key=lambda x: x["pred_wait_mins"])
wait_saved = best["pred_wait_mins"] - best_offpeak["pred_wait_mins"]
from datetime import datetime, timedelta

# 1. Your selected Arrival Time (e.g., 07:00 PM)
arrival_dt = datetime.now().replace(hour=target_hour, minute=target_minute, second=0)

# 2. Subtract drive_mins to get your Departure Time (e.g., 07:00 PM - 3 min = 06:57 PM)
departure_dt = arrival_dt - timedelta(minutes=round(best["drive_mins"]))

adv_col1, adv_col2 = st.columns([3.2, 1.0])
with adv_col1:
    # Only show advice when selected time has rush/queue delay (>= 5 mins) and a better time exists
    if best["pred_wait_mins"] >= 5.0 and wait_saved >= 3.0:
        opt_arr = datetime.now().replace(hour=int(best_offpeak["hour"]), minute=0, second=0)
        opt_dep = opt_arr - timedelta(minutes=round(best["drive_mins"]))
        st.markdown(
            f'<div class="advisor-box">⚠️ <b>Rush Hour Alert:</b> High queue delay (<b>{best["pred_wait_mins"]:.1f} min</b>) at <b>{arrival_dt.strftime("%I:%M %p")}</b>. Arrive by <b>{opt_arr.strftime("%I:%M %p")}</b> (🚗 leave by <b>{opt_dep.strftime("%I:%M %p")}</b>) to save <b>{wait_saved:.1f} min</b> at <b>{best["name"]}</b>.</div>',
            unsafe_allow_html=True
        )
    else:
        # Show only your clean Arrival & Departure summary without rush advice
        st.markdown(
            f'<div class="advisor-box">🚗 <b>Arrival:</b> <b>{arrival_dt.strftime("%I:%M %p")}</b> &nbsp;|&nbsp; <b>Leave by:</b> <b>{departure_dt.strftime("%I:%M %p")}</b> (Est. wait: <b>{best["pred_wait_mins"]:.1f} min</b>)</div>',
            unsafe_allow_html=True
        )


with adv_col2:
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    # 1. Top button (around line 315)
    gmaps_url = f"https://google.com/maps/dir/?api=1&origin={user_lat},{user_lng}&destination={best['lat']},{best['lng']}"
    st.link_button("🧭 Start Google Maps Route", gmaps_url, use_container_width=True)

    
# ---------------------------------------------------------
tab_map, tab_forecast, tab_sim = st.tabs([
    "🗺️ Live GPS Map & Leaderboard",
    "📊 24-Hour Demand & Queue Analyzer",
    "🧪 What-If Charger Capacity Simulator"
])

# --- TAB 1: INTERACTIVE MAP + LEADERBOARD ---
with tab_map:
    m_col, t_col = st.columns([1.3, 1.0])
    with m_col:
        st.caption("🔵 Your Location  |  ⭐ #1 Best Pick  |  🟢 <5m Wait  |  🟠 5–15m Wait  |  🔴 >15m Wait")
        tile_name = "CartoDB dark_matter" if "Dark" in map_style else "OpenStreetMap"
        m = folium.Map(location=[user_lat, user_lng], zoom_start=13, tiles=tile_name)

        # Search radius circle
        folium.Circle(
            [user_lat, user_lng],
            radius=radius_km * 1000,
            color="#38bdf8",
            fill=True,
            fill_opacity=0.05,
            weight=1
        ).add_to(m)

        # User pin
        folium.Marker(
            [user_lat, user_lng],
            tooltip="Your GPS Location",
            icon=folium.Icon(color="blue", icon="user", prefix="fa")
        ).add_to(m)

        # Route line to #1 station
        folium.PolyLine(
            [[user_lat, user_lng], [best["lat"], best["lng"]]],
            color="#10b981", weight=4, opacity=0.85, dash_array="8"
        ).add_to(m)

        for idx_r, row in ranked_df.iterrows():
            w = row["pred_wait_mins"]
            pin_col = "darkgreen" if idx_r == 0 else ("green" if w < 5 else ("orange" if w <= 15 else "red"))
            nav_link = f"https://google.com/maps/dir/?api=1&origin={user_lat},{user_lng}&destination={row['lat']},{row['lng']}"
            popup_html = f"""
            <div style="font-family:Inter,sans-serif; width:230px; color:#0f172a;">
                <b style="font-size:14px;">#{idx_r+1} {row['name']}</b><br>
                <span style="color:#0284c7; font-weight:600;">{row['operator']}</span>
                <hr style="margin:6px 0;">
                <b>Distance:</b> {row['distance_km']} km ({row['drive_mins']} min)<br>
                <b>Queue Wait:</b> {row['pred_wait_mins']:.1f} min<br>
                <b>Est. Bill ({kwh_needed:.0f} kWh):</b> ₹{row['est_cost_inr']:.0f} ({row['charge_mins']:.0f} min)<br>
                <b>Power:</b> {row['max_power_kw']:.0f} kW ({int(row['n_points'])} plugs)<br><br>
                <button onclick="window.open('{nav_link}', '_blank')" style="width:100%; border:none; cursor:pointer; text-align:center; background:#10b981; color:white; padding:8px; border-radius:6px; font-weight:bold;">🧭 Navigate in Google Maps</button>
            </div>
            """

            folium.Marker(
                [row["lat"], row["lng"]],
                popup=folium.Popup(popup_html, max_width=260),
                tooltip=f"#{idx_r+1} {row['name']} • Wait: {w:.1f} min • ₹{row['est_cost_inr']:.0f}",
                icon=folium.Icon(color=pin_col, icon="bolt", prefix="fa")
            ).add_to(m)

        st_folium(m, width=None, height=500, returned_objects=[])

    with t_col:
        st.subheader("📋 Ranked Stations (Fastest Total Time)")
        ranked_df["Traffic"] = np.where(
            ranked_df["pred_utilization"] < 0.40, "🟢 Low",
            np.where(ranked_df["pred_utilization"] <= 0.75, "🟡 Mod", "🔴 High")
        )
        board = ranked_df[["name", "Traffic", "pred_wait_mins", "distance_km", "est_cost_inr"]].head(10).copy()
        board.columns = ["Station", "Traffic", "Wait (m)", "Dist (km)", "Bill (₹)"]
        board["Wait (m)"] = board["Wait (m)"].round(1)
        st.dataframe(board, use_container_width=True, hide_index=True, height=465)

# --- TAB 2: 24-HOUR DEMAND & QUEUE ANALYZER ---
with tab_forecast:
    st.subheader("📊 24-Hour Station Demand & Queue Curve")
    sel_station = st.selectbox("Choose a nearby station to inspect:", ranked_df["name"].tolist(), index=0)
    s_row = ranked_df[ranked_df["name"] == sel_station].iloc[0]

    s_preds = [predict_stations_hybrid(pd.DataFrame([s_row]), h, day_idx, kwh_needed=kwh_needed).iloc[0] for h in hours_24]
    y_dem = [p["pred_demand_kwh"] for p in s_preds]
    y_wait = [p["pred_wait_mins"] for p in s_preds]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours_24, y=y_dem, name="Predicted Demand (kWh)",
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.15)",
        line=dict(color="#38bdf8", width=3)
    ))
    fig.add_trace(go.Scatter(
        x=hours_24, y=y_wait, name="Queue Wait Time (min)",
        yaxis="y2", line=dict(color="#f87171", width=3, dash="dot")
    ))
    fig.add_vline(x=target_hour, line_dash="dash", line_color="#34d399", annotation_text=f"Selected ({target_hour:02d}:00)")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.5)",
        height=400,
        xaxis=dict(title="Hour of Day (00:00 – 23:00)", dtick=2),
        yaxis=dict(title="Forecasted Demand (kWh)"),
        yaxis2=dict(title="Queue Wait Time (min)", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 3: WHAT-IF CHARGER CAPACITY SIMULATOR ---
with tab_sim:
    st.subheader("🧪 Infrastructure Expansion Simulator (For Planners & Operators)")
    st.caption("Test how adding extra charging points or upgrading power kW reduces rush-hour queues using your Hybrid LSTM + XGBoost model.")

    sim_station = st.selectbox("Select Station to Upgrade:", ranked_df["name"].tolist(), index=0, key="sim_sel")
    base_st = ranked_df[ranked_df["name"] == sim_station].iloc[0].copy()

    sc1, sc2 = st.columns(2)
    extra_plugs = sc1.slider("➕ Add Extra Charging Points", min_value=0, max_value=8, value=2)
    upgraded_kw = sc2.select_slider("⚡ Upgrade Charger Power (kW)", options=[7.4, 15.0, 30.0, 60.0, 120.0, 240.0], value=60.0)

    upgraded_st = base_st.copy()
    upgraded_st["n_points"] = int(base_st["n_points"]) + extra_plugs
    upgraded_st["dc_points"] = int(base_st["dc_points"]) + extra_plugs
    upgraded_st["max_power_kw"] = max(float(base_st["max_power_kw"]), float(upgraded_kw))

    sim_after = predict_stations_hybrid(pd.DataFrame([upgraded_st]), target_hour, day_idx, kwh_needed=kwh_needed).iloc[0]

    b1, b2, b3 = st.columns(3)
    b1.metric("Current Queue Wait", f"{base_st['pred_wait_mins']:.1f} min", f"{int(base_st['n_points'])} pts @ {base_st['max_power_kw']:.0f} kW")
    b2.metric("After Upgrade Queue Wait", f"{sim_after['pred_wait_mins']:.1f} min", f"{sim_after['pred_wait_mins'] - base_st['pred_wait_mins']:.1f} min change", delta_color="inverse")
    b3.metric("Your EV Charge Time", f"{sim_after['charge_mins']:.0f} min", f"{sim_after['charge_mins'] - base_st['charge_mins']:.0f} min faster", delta_color="inverse")














# 
# ---------------------------------------------------------
# ---------------------------------------------------------
# 7. RECRUITER URL GATE + CLICK-TO-EXPAND ABOUT SECTION & FOOTER
# ---------------------------------------------------------
st.markdown("<br><hr style='border: 1px solid rgba(148, 163, 184, 0.18);'>", unsafe_allow_html=True)

is_recruiter_link = st.query_params.get("view", "").lower() == "recruiter"
show_details = st.session_state.get("show_recruiter_details", False)

if is_recruiter_link:
    footer_c1, footer_c2, footer_c3 = st.columns([1.2, 2.0, 1.2])
    with footer_c2:
        st.markdown("""
        <div style="text-align: center; color: #94a3b8; font-size: 0.85rem;">
            © 2026 <b>VoltGrid AI</b> • Built by <b>Dev</b> • All Rights Reserved.<br>
            <span style="font-size: 0.78rem; color: #64748b;">
                Powered by Hybrid LSTM + XGBoost Forecasting & OpenStreetMap Geospatial Data
            </span>
        </div>
        """, unsafe_allow_html=True)

    with footer_c3:
        btn_label = "✖ Hide Project Architecture" if show_details else "👨‍💻 About / Recruiter"
        if st.button(btn_label, use_container_width=True):
            st.session_state["show_recruiter_details"] = not show_details
            st.rerun()

    # ONLY renders when the recruiter clicks the "About / Recruiter" button
    if show_details:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(16, 185, 129, 0.12));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 14px;
            padding: 16px 20px;
            margin: 16px 0;
        ">
            <span style="background:#0284c7; color:white; padding:3px 10px; border-radius:999px; font-size:0.75rem; font-weight:700;">
                RECRUITER & TECHNICAL PORTFOLIO VIEW
            </span>
            <h3 style="margin:8px 0 4px 0; color:#f8fafc;">🧠 ChargeSmart — System Architecture & Model Benchmarks</h3>
            <p style="margin:0; color:#94a3b8; font-size:0.88rem;">
                End-to-end geospatial & temporal ML pipeline trained on 30,601 Indian EV stations + M/M/c Erlang-C queuing dynamics.
            </p>
        </div>
        """, unsafe_allow_html=True)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.markdown("""
            **1. Hybrid ML Pipeline**
            * **Data Engineering:** Cleaned 30,601 Indian stations across 37 states/UTs; resolved missing cities/PINs offline via `cKDTree` spatial indexing & hierarchical tariff/power imputation.
            * **Stage 1 (Multi-Output LSTM):** 24-hour sliding windows capturing diurnal demand & rush-hour cycles (`Huber` loss, `98.49%` scaled val accuracy).
            * **Stage 2 (Chained XGBoost):** Stacks LSTM temporal outputs with hardware specs (`kW`, `CCS2`, `3-Pin`), price, and predicted utilization ratios.
            """)
        with d2:
            st.markdown("""
            **2. Test Set Evaluation Metrics**
            * **Hybrid Demand R²:** `0.9834` (`1.542 kWh MAE`)
            * **Demand sMAPE Cut:** `21.65%` (LSTM) $\\rightarrow$ **`11.29%`** (Hybrid)
            * **Hybrid Wait-Time R²:** `0.7794` (`+0.050` lift over LSTM)
            * **Map Congestion Zone Accuracy:** **`93.07%`** (Green `<5m` / Yellow `5–15m` / Red `>15m`)
            """)
        with d3:
            st.markdown("""
            **3. Production Stack & Features**
            * **ML & Queuing:** TensorFlow/Keras, XGBoost, SciPy, M/M/c Erlang-C Queue Theory
            * **Geospatial Engine:** Haversine KDTree search + OpenStreetMap (`Folium`) + Google Maps routing
            * **Driver Optimization:** Ranks stations by lowest total trip delay (`Drive Time + Queue Wait`).
            """)

        st.markdown("#### 📈 Model Ablation Comparison (Out-of-Sample Test Set)")
        ablation_df = pd.DataFrame({
            "Model Stage": [
                "LSTM Only — Charging Demand (kWh)",
                "Hybrid LSTM + XGBoost — Charging Demand (kWh)",
                "LSTM Only — Queue Wait Time (mins)",
                "Hybrid LSTM + XGBoost — Queue Wait Time (mins)"
            ],
            "RMSE": [5.032, 4.885, 60.864, 54.939],
            "MAE": [1.820, 1.542, 14.206, 12.707],
            "sMAPE (%)": ["21.65%", "11.29%", "38.24%", "26.38%"],
            "R² Score": [0.9824, 0.9834, 0.7293, 0.7794]
        })
        st.dataframe(ablation_df, use_container_width=True, hide_index=True)

else:
   st.markdown(
    """
    <div style="
        margin-top: 2rem;
        padding: 1.2rem;
        background-color: #131b2e;
        border: 1px solid #24304a;
        border-radius: 10px;
        text-align: center;
        color: #94a3b8;
        font-size: 0.85rem;
    ">
        <div style="margin-bottom: 0.35rem;">
            <a href="https://your-portfolio-or-license-url.com" target="_blank" style="color: #e2e8f0; text-decoration: none;">
                © 2026 <strong>VoltGrid AI</strong> • Built by Dev kumar • All Rights Reserved.
            </a>
        </div>
        <div style="margin-bottom: 0.5rem; font-size: 0.8rem; color: #64748b;">
            Powered by Hybrid LSTM + XGBoost Forecasting &amp; OpenStreetMap Geospatial Data
        </div>
        <div style="display: flex; justify-content: center; gap: 1.2rem; font-size: 0.85rem;">
            <a href="mailto:bcam2dev@gmail.com" style="color: #34d399; text-decoration: none;">
                ✉️ Contact Email
            </a>
            <span style="color: #334155;">|</span>
            <a href="https://github.com" target="_blank" style="color: #38bdf8; text-decoration: none;">
                💻 GitHub 
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
