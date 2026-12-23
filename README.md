---
title: ChargeSmart — EV Demand & Queue Navigator
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: streamlit
sdk_version: 1.60.0
app_file: app.py
pinned: false
---

# ⚡ ChargeSmart (VoltGrid AI) — EV Demand & Queue Navigator

An end-to-end geospatial and temporal machine learning system that forecasts **EV charging demand (kWh)** and **station queue wait times (minutes)** across **30,601 Indian charging stations** spanning **37 states and union territories**.

Powered by a **two-stage Hybrid LSTM + XGBoost architecture**, **M/M/c Erlang-C queuing theory**, and **Haversine KDTree spatial indexing**, ChargeSmart recommends optimal charging stations by minimizing total trip delay (`Drive Time + Queue Wait`).

> **[🔗 Live Interactive App on Hugging Face Spaces](#)** *(Replace `#` with your live Space URL after deploying)*

![ChargeSmart Dashboard](assets/dashboard.png)

---

## 🚀 Key Features

* **Two-Stage Hybrid Forecasting:** Combines a Multi-Output LSTM (capturing 24-hour diurnal demand and rush-hour cycles) with a Chained XGBoost regressor that stacks temporal outputs alongside charger hardware specs (`kW`, `CCS2`, `3-Pin`), tariffs, and utilization ratios.
* **Geospatial Station Discovery:** Uses Haversine `cKDTree` spatial indexing with **OpenStreetMap (`Folium`)** and **Google Maps** routing to find nearby chargers and rank them by lowest total delay.
* **Real-Time Congestion Zone Mapping:** Classifies stations into live congestion zones with **93.07% accuracy** (`Green < 5m` | `Yellow 5–15m` | `Red > 15m`).
* **Interactive Analytics & Simulation:** Includes a **24-Hour Demand & Queue Analyzer** and a **What-If Charger Capacity Simulator** to test how adding new plugs reduces peak wait times.

---

## 🧠 System Architecture & Data Pipeline

1. **Data Engineering & Spatial Imputation:**
   * Cleaned and standardized **30,601 Indian EV charging stations** across 37 states/UTs.
   * Resolved missing cities and PIN codes offline via `cKDTree` spatial nearest-neighbor indexing and hierarchical tariff/power imputation.
   * Modeled station queue dynamics using **M/M/c Erlang-C** queuing principles.
2. **Stage 1 — Multi-Output LSTM:**
   * Processes 24-hour sliding time windows to learn diurnal charging demand and rush-hour congestion cycles (trained with Huber loss, achieving **98.49%** scaled validation accuracy).
3. **Stage 2 — Chained XGBoost:**
   * Stacks Stage 1 LSTM temporal forecasts with static station metadata (connector types, power rating in kW, pricing, and predicted utilization ratios) to refine point predictions.

---

## 📈 Out-of-Sample Test Set Benchmarks

| Model Stage | Target Variable | RMSE | MAE | sMAPE (%) | R² Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LSTM Only** | Charging Demand (`kWh`) | 5.032 | 1.820 | 21.65% | 0.9824 |
| **Hybrid LSTM + XGBoost** | Charging Demand (`kWh`) | **4.885** | **1.542** | **11.29%** | **0.9834** |
| **LSTM Only** | Queue Wait Time (`mins`) | 60.864 | 14.206 | 38.24% | 0.7293 |
| **Hybrid LSTM + XGBoost** | Queue Wait Time (`mins`) | **54.939** | **12.707** | **26.38%** | **0.7794** |

### Key Takeaways
* **47.8% reduction in Demand sMAPE** (`21.65%` → `11.29%`) by stacking XGBoost on top of LSTM temporal embeddings.
* **+0.050 R² lift** and **11.86% reduction in Wait-Time sMAPE** (`38.24%` → `26.38%`) on complex queue delay estimation.
* **93.07% accuracy** in classifying real-time map congestion tiers.

---

## 🛠️ Tech Stack

* **Deep Learning & ML:** TensorFlow / Keras, XGBoost, Scikit-Learn, SciPy (`cKDTree`, Erlang-C queuing)
* **Geospatial & Visualization:** Folium, Streamlit-Folium, Plotly, OpenStreetMap, Google Maps Routing
* **Application & Data:** Streamlit, Pandas, NumPy, Joblib

---

## 📁 Project Structure

```text
EV-Queue-Station-Finder/
├── assets/
│   └── dashboard.png          # Application & architecture screenshots
├── models/                    # Saved LSTM (.keras/.h5) & XGBoost artifacts
├── app.py                     # Main Streamlit application & inference UI
├── requirements.txt           # Pinned Python dependencies
├── .gitignore                 # Excludes local venv & proprietary dataset
└── README.md                  # Project documentation & benchmarks



*(Note: To protect proprietary data engineering work, the cleaned 30,601-station dataset is stored privately and loaded securely at runtime via environment secrets.)*

---
```
## ⚙️ Local Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure dataset access & run the app:**
   Add your Hugging Face read token to `.streamlit/secrets.toml` (`HF_TOKEN = "your_token"`) or place your local CSV in `dataset/`, then launch Streamlit:
   ```bash
   streamlit run app.py
   ```
