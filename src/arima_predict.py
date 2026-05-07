import joblib
import pandas as pd


def arima_forecast(
    state_name,
    steps=8
):

    # Load model
    model_path = (
        f"models/arima_{state_name}.pkl"
    )

    model = joblib.load(model_path)

    # Forecast
    preds = model.forecast(
        steps=steps
    )

    # Create future dates
    future_dates = pd.date_range(
        start=pd.Timestamp.today(),
        periods=steps,
        freq='W'
    )

    result = pd.DataFrame({
        'Date': future_dates,
        'Forecast': preds.values
    })

    return result