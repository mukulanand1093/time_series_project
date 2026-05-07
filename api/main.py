from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd

from src.data_processing import (
    load_data,
    filter_category,
    preprocess_data
)

from src.feature_engineering import (
    apply_feature_engineering
)

from src.predict import (
    forecast_future
)

from src.prophet_predict import (
    prophet_forecast
)

from src.arima_predict import (
    arima_forecast
)

from src.lstm_predict import (
    lstm_forecast
)

# =====================================================
# LOAD BEST MODELS
# =====================================================

best_models = pd.read_csv(
    "results/best_models.csv"
)

# =====================================================
# LOAD DATA
# =====================================================

DATA_PATH = "data/Forecasting Case- Study.xlsx"

df = load_data(DATA_PATH)

df = filter_category(
    df,
    category="Beverages"
)

df = preprocess_data(df)

df = apply_feature_engineering(df)

# =====================================================
# FASTAPI APP
# =====================================================

app = FastAPI(
    title="Forecasting API",
    version="1.0"
)

# =====================================================
# REQUEST SCHEMA
# =====================================================

class ForecastRequest(BaseModel):

    state: str
    weeks: int = 8

# =====================================================
# ROOT ENDPOINT
# =====================================================

@app.get("/")
def home():

    return {
        "message": "Forecasting API Running"
    }

# =====================================================
# FORECAST ENDPOINT
# =====================================================

@app.post("/forecast")
def forecast(request: ForecastRequest):

    state = request.state
    weeks = request.weeks

    # ==========================
    # GET BEST MODEL
    # ==========================

    row = best_models[
        best_models['State'] == state
    ]

    if len(row) == 0:

        return {
            "error": f"No model found for {state}"
        }

    best_model = row.iloc[0]['Model']

    # ==========================
    # GENERATE FORECAST
    # ==========================

    if best_model == "XGBoost":

        forecast_df = forecast_future(
            df,
            state,
            weeks
        )

    elif best_model == "Prophet":

        forecast_df = prophet_forecast(
            state,
            weeks
        )

    elif best_model == "ARIMA":

        forecast_df = arima_forecast(
            state,
            weeks
        )

    elif best_model == "LSTM":

        forecast_df = lstm_forecast(
            df,
            state,
            weeks
        )

    else:

        return {
            "error": "Invalid model"
        }

    # ==========================
    # RESPONSE
    # ==========================

    forecast_df['Date'] = (
        forecast_df['Date']
        .astype(str)
    )

    return {
        "state": state,
        "best_model": best_model,
        "forecast": forecast_df.to_dict(
            orient='records'
        )
    }