import numpy as np
import pandas as pd
import joblib

from tensorflow.keras.models import load_model


SEQUENCE_LENGTH = 12


def lstm_forecast(
    df,
    state_name,
    steps=8
):

    # Load model
    model = load_model(
        f"models/lstm_{state_name}.keras"
    )

    scaler = joblib.load(
        f"models/lstm_scaler_{state_name}.pkl"
    )

    # State history
    state_df = df[
        df['State'] == state_name
    ].copy()

    history = (
        state_df['Total']
        .values
        .reshape(-1, 1)
    )

    history_scaled = scaler.transform(
        history
    )

    sequence = history_scaled[
        -SEQUENCE_LENGTH:
    ]

    forecasts = []

    for _ in range(steps):

        X_input = np.array(
            sequence
        ).reshape(
            1,
            SEQUENCE_LENGTH,
            1
        )

        pred_scaled = model.predict(
            X_input,
            verbose=0
        )

        pred = scaler.inverse_transform(
            pred_scaled
        )[0][0]

        forecasts.append(pred)

        sequence = np.append(
            sequence[1:],
            pred_scaled,
            axis=0
        )

    future_dates = pd.date_range(
        start=pd.Timestamp.today(),
        periods=steps,
        freq='W'
    )

    result = pd.DataFrame({
        'Date': future_dates,
        'Forecast': forecasts
    })

    return result