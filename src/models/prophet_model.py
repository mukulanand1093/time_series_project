from prophet import Prophet

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error
)

import pandas as pd
import joblib
import os


def train_prophet(
    train_df,
    val_df,
    state_name
):

    # Filter state data
    train_state = train_df[
        train_df['State'] == state_name
    ].copy()

    val_state = val_df[
        val_df['State'] == state_name
    ].copy()

    # Prophet format
    prophet_train = train_state[
        ['Date', 'Total']
    ].rename(columns={
        'Date': 'ds',
        'Total': 'y'
    })

    prophet_val = val_state[
        ['Date', 'Total']
    ].rename(columns={
        'Date': 'ds',
        'Total': 'y'
    })

    # Model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    # Train
    model.fit(prophet_train)

    # Predict validation
    forecast = model.predict(
        prophet_val[['ds']]
    )

    preds = forecast['yhat'].values

    # Metrics
    mse = mean_squared_error(
        prophet_val['y'],
        preds
    )

    rmse = mse ** 0.5

    mape = mean_absolute_percentage_error(
        prophet_val['y'],
        preds
    )

    # Save model
    os.makedirs("models", exist_ok=True)

    model_path = (
        f"models/prophet_{state_name}.pkl"
    )

    joblib.dump(model, model_path)

    return {
        "state": state_name,
        "rmse": rmse,
        "mape": mape,
        "model_path": model_path
    }