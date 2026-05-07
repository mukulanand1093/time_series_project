from statsmodels.tsa.statespace.sarimax import (
    SARIMAX
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error
)

import pandas as pd
import joblib
import os


def train_arima(
    train_df,
    val_df,
    state_name
):

    # ==========================
    # FILTER STATE DATA
    # ==========================

    train_state = train_df[
        train_df['State'] == state_name
    ].copy()

    val_state = val_df[
        val_df['State'] == state_name
    ].copy()

    # ==========================
    # SORT BY DATE
    # ==========================

    train_state = train_state.sort_values(
        'Date'
    )

    val_state = val_state.sort_values(
        'Date'
    )

    # ==========================
    # CREATE TIME SERIES
    # ==========================

    train_series = pd.Series(
        train_state['Total'].values,
        index=pd.DatetimeIndex(
            train_state['Date']
        )
    ).astype(float)

    train_series = train_series.asfreq('W')

    val_series = pd.Series(
        val_state['Total'].values,
        index=pd.DatetimeIndex(
            val_state['Date']
        )
    ).astype(float)

    val_series = val_series.asfreq('W')

    # ==========================
    # SARIMA MODEL
    # ==========================

    model = SARIMAX(
        train_series,

        order=(1, 1, 1),

        seasonal_order=(1, 1, 1, 12),

        enforce_stationarity=False,
        enforce_invertibility=False
    )

    # ==========================
    # TRAIN MODEL
    # ==========================

    fitted_model = model.fit(
        disp=False
    )

    # ==========================
    # VALIDATION FORECAST
    # ==========================

    preds = fitted_model.forecast(
        steps=len(val_series)
    )

    # ==========================
    # EVALUATION METRICS
    # ==========================

    mse = mean_squared_error(
        val_series,
        preds
    )

    rmse = mse ** 0.5

    mape = mean_absolute_percentage_error(
        val_series,
        preds
    )

    # ==========================
    # SAVE MODEL
    # ==========================

    os.makedirs(
        "models",
        exist_ok=True
    )

    model_path = (
        f"models/arima_{state_name}.pkl"
    )

    joblib.dump(
        fitted_model,
        model_path
    )

    # ==========================
    # RETURN RESULTS
    # ==========================

    return {
        "state": state_name,
        "rmse": rmse,
        "mape": mape,
        "model_path": model_path
    }