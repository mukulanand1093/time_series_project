import pandas as pd
import numpy as np
import joblib


FEATURES = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'month',
    'weekofyear',
    'quarter',
    'is_holiday'
]


def forecast_future(
    df,
    state_name,
    steps=8
):

    # Load trained model
    model_path = f"models/xgboost_{state_name}.pkl"

    model = joblib.load(model_path)

    # State history
    state_df = df[
        df['State'] == state_name
    ].copy()

    state_df = state_df.sort_values('Date')

    history = state_df.copy()

    forecasts = []

    for i in range(steps):

        # Latest date
        last_date = history['Date'].max()

        # Next week
        next_date = last_date + pd.Timedelta(weeks=1)

        # Create feature row
        new_row = {}

        # Lag features
        new_row['lag_1'] = history['Total'].iloc[-1]

        new_row['lag_7'] = (
            history['Total'].iloc[-7]
            if len(history) >= 7
            else history['Total'].mean()
        )

        new_row['lag_30'] = (
            history['Total'].iloc[-30]
            if len(history) >= 30
            else history['Total'].mean()
        )

        # Rolling features
        new_row['rolling_mean_7'] = (
            history['Total']
            .tail(7)
            .mean()
        )

        new_row['rolling_std_7'] = (
            history['Total']
            .tail(7)
            .std()
        )

        # Time features
        new_row['month'] = next_date.month

        new_row['weekofyear'] = (
            next_date.isocalendar().week
        )

        new_row['quarter'] = next_date.quarter

        # Holiday
        new_row['is_holiday'] = 0

        # Convert to dataframe
        X_future = pd.DataFrame([new_row])

        # Predict
        pred = model.predict(
            X_future[FEATURES]
        )[0]

        # Save prediction
        forecasts.append({
            'Date': next_date,
            'Forecast': pred
        })

        # Append prediction into history
        new_history_row = {
            'Date': next_date,
            'Total': pred
        }

        history = pd.concat([
            history,
            pd.DataFrame([new_history_row])
        ], ignore_index=True)

    return pd.DataFrame(forecasts)