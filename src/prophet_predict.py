import joblib
import pandas as pd


def prophet_forecast(
    state_name,
    steps=8
):

    # Load model
    model_path = (
        f"models/prophet_{state_name}.pkl"
    )

    model = joblib.load(model_path)

    # Future dataframe
    future = model.make_future_dataframe(
        periods=steps,
        freq='W'
    )

    # Forecast
    forecast = model.predict(future)

    # Return last predictions
    result = forecast[
        ['ds', 'yhat']
    ].tail(steps)

    result = result.rename(columns={
        'ds': 'Date',
        'yhat': 'Forecast'
    })

    return result