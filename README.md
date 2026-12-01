# SkyWarden: Self-Monitoring Agentic Weather & AQI Forecaster

**SkyWarden** watches the sky and watches itself: it forecasts 6 weather and air-quality metrics for Multan, Pakistan, 24 hours ahead, and its agents detect drift and retrain automatically.

> Status: In development (10Pearls Shine, Data Sciences project)

## Overview
An end-to-end automated system with a LangGraph agent layer that writes alerts, produces a news-style weather report, and monitors its own data and model drift.

## Metrics Forecasted
AQI, Temperature (°C), Precipitation (mm and rain probability), Humidity (%), UV Index, Wind (speed and direction)

## Architecture
```
OpenWeather + AQICN APIs
        |
Feature Pipeline (hourly, GitHub Actions)
        |
Hopsworks Feature Store --> Training Pipeline (daily + on drift)
        |                          |
        |                   Model Registry
        v                          |
   LangGraph Agents <--------------+
   - Forecast Agent
   - Alert Agent
   - Weather Report Agent
   - Drift Agent
        |
Streamlit Dashboard (forecasts, alerts, SHAP/LIME, drift events)
```

## Tech Stack
Python, Scikit-learn, SARIMAX/Prophet, PyTorch/TensorFlow (LSTM), Hopsworks (Feature Store and Model Registry), LangGraph, Groq LLM API, GitHub Actions, Streamlit, SHAP/LIME

## Key Features
- Hourly data ingestion, source fusion, and a documented imputation strategy
- 3 model families (statistical, classical ML, deep learning) compared against a 24h naive baseline
- Time-based train/validation split; a new model replaces the current one only if it scores better
- 4-agent LangGraph system with LLM fallbacks and full logging (forecast ledger, agent call log, drift log)
- Data drift and model drift detection with automatic retraining
- Explainability with SHAP/LIME
- Public live dashboard

## Setup
```bash
git clone https://github.com/AK46183/skywarden.git
cd skywarden
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (never commit it):
```
OPENWEATHER_API_KEY=
AQICN_API_TOKEN=
HOPSWORKS_API_KEY=
HOPSWORKS_PROJECT=agentweathermultan
GROQ_API_KEY=
```

## Author
Aysha Yaqoob
