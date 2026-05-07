import sys
import os

sys.path.append(os.path.abspath("."))

from src.data_processing import (
    load_data,
    filter_category,
    preprocess_data
)

from src.feature_engineering import (
    apply_feature_engineering
)

from src.train_test_split import split_data

# =====================================================
# XGBOOST
# =====================================================

from src.models.xgboost_model import (
    train_xgboost
)

from src.predict import (
    forecast_future
)

# =====================================================
# PROPHET
# =====================================================

from src.models.prophet_model import (
    train_prophet
)

from src.prophet_predict import (
    prophet_forecast
)

# =====================================================
# ARIMA / SARIMA
# =====================================================

from src.models.arima_model import (
    train_arima
)

from src.arima_predict import (
    arima_forecast
)

# =====================================================
# LSTM
# =====================================================

from src.models.lstm_model import (
    train_lstm
)

from src.lstm_predict import (
    lstm_forecast
)

# =====================================================
# MODEL SELECTION
# =====================================================

from src.model_selection import (
    combine_results,
    select_best_model,
    save_results
)

DATA_PATH = "data/Forecasting Case- Study.xlsx"


def main():

    # =====================================================
    # LOAD DATA
    # =====================================================

    df = load_data(DATA_PATH)

    print("\nOriginal Shape:", df.shape)

    # =====================================================
    # FILTER CATEGORY
    # =====================================================

    df = filter_category(
        df,
        category="Beverages"
    )

    print("\nAfter Category Filter:", df.shape)

    # =====================================================
    # PREPROCESSING
    # =====================================================

    df = preprocess_data(df)

    print("\nAfter Preprocessing:", df.shape)

    # =====================================================
    # FEATURE ENGINEERING
    # =====================================================

    df = apply_feature_engineering(df)

    print("\nAfter Feature Engineering:", df.shape)

    # =====================================================
    # TRAIN / VALIDATION SPLIT
    # =====================================================

    train, val = split_data(df)

    print("\nTrain Shape:", train.shape)
    print("Validation Shape:", val.shape)

    # =====================================================
    # STATES
    # =====================================================

    states = train['State'].unique()

    sample_state = states[0]

    # =====================================================
    # XGBOOST TRAINING
    # =====================================================

    print("\n==========================")
    print("XGBOOST TRAINING")
    print("==========================")

    xgb_results = []

    for state in states:

        print(f"\nTraining XGBoost for {state}...")

        result = train_xgboost(
            train,
            val,
            state
        )

        xgb_results.append(result)

        print(result)

    # =====================================================
    # XGBOOST PERFORMANCE
    # =====================================================

    print("\n==========================")
    print("XGBOOST PERFORMANCE")
    print("==========================")

    for result in xgb_results:

        print(
            f"State: {result['state']} | "
            f"RMSE: {result['rmse']:.2f} | "
            f"MAPE: {result['mape']:.4f}"
        )

    # =====================================================
    # XGBOOST FUTURE FORECAST
    # =====================================================

    print(
        f"\nGenerating XGBoost "
        f"8-week forecast for {sample_state}..."
    )

    xgb_future = forecast_future(
        df,
        sample_state,
        steps=8
    )

    print("\nXGBoost Future Forecast:")
    print(xgb_future)

    # =====================================================
    # PROPHET TRAINING
    # =====================================================

    print("\n==========================")
    print("PROPHET TRAINING")
    print("==========================")

    prophet_results = []

    for state in states:

        print(f"\nTraining Prophet for {state}...")

        result = train_prophet(
            train,
            val,
            state
        )

        prophet_results.append(result)

        print(result)

    # =====================================================
    # PROPHET PERFORMANCE
    # =====================================================

    print("\n==========================")
    print("PROPHET PERFORMANCE")
    print("==========================")

    for result in prophet_results:

        print(
            f"State: {result['state']} | "
            f"RMSE: {result['rmse']:.2f} | "
            f"MAPE: {result['mape']:.4f}"
        )

    # =====================================================
    # PROPHET FUTURE FORECAST
    # =====================================================

    print(
        f"\nGenerating Prophet "
        f"8-week forecast for {sample_state}..."
    )

    prophet_future = prophet_forecast(
        sample_state,
        steps=8
    )

    print("\nProphet Future Forecast:")
    print(prophet_future)

    # =====================================================
    # ARIMA TRAINING
    # =====================================================

    print("\n==========================")
    print("ARIMA TRAINING")
    print("==========================")

    arima_results = []

    for state in states:

        print(f"\nTraining ARIMA for {state}...")

        result = train_arima(
            train,
            val,
            state
        )

        arima_results.append(result)

        print(result)

    # =====================================================
    # ARIMA PERFORMANCE
    # =====================================================

    print("\n==========================")
    print("ARIMA PERFORMANCE")
    print("==========================")

    for result in arima_results:

        print(
            f"State: {result['state']} | "
            f"RMSE: {result['rmse']:.2f} | "
            f"MAPE: {result['mape']:.4f}"
        )

    # =====================================================
    # ARIMA FUTURE FORECAST
    # =====================================================

    print(
        f"\nGenerating ARIMA "
        f"8-week forecast for {sample_state}..."
    )

    arima_future = arima_forecast(
        sample_state,
        steps=8
    )

    print("\nARIMA Future Forecast:")
    print(arima_future)

    # =====================================================
    # LSTM TRAINING
    # =====================================================

    print("\n==========================")
    print("LSTM TRAINING")
    print("==========================")

    lstm_results = []

    for state in states:

        print(f"\nTraining LSTM for {state}...")

        result = train_lstm(
            train,
            val,
            state
        )

        lstm_results.append(result)

        print(result)

    # =====================================================
    # LSTM PERFORMANCE
    # =====================================================

    print("\n==========================")
    print("LSTM PERFORMANCE")
    print("==========================")

    for result in lstm_results:

        print(
            f"State: {result['state']} | "
            f"RMSE: {result['rmse']:.2f} | "
            f"MAPE: {result['mape']:.4f}"
        )

    # =====================================================
    # LSTM FUTURE FORECAST
    # =====================================================

    print(
        f"\nGenerating LSTM "
        f"8-week forecast for {sample_state}..."
    )

    lstm_future = lstm_forecast(
        df,
        sample_state,
        steps=8
    )

    print("\nLSTM Future Forecast:")
    print(lstm_future)

    # =====================================================
    # MODEL COMPARISON
    # =====================================================

    print("\n==========================")
    print("MODEL COMPARISON")
    print("==========================")

    results_df = combine_results(
        xgb_results,
        prophet_results,
        arima_results,
        lstm_results
    )

    print("\nAll Model Results:")
    print(results_df)

    # =====================================================
    # BEST MODEL SELECTION
    # =====================================================

    best_models = select_best_model(
        results_df
    )

    print("\nBest Models By State:")
    print(best_models)

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    save_results(
        results_df,
        best_models
    )


if __name__ == "__main__":
    main()