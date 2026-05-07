import pandas as pd
import os


def combine_results(
    xgb_results,
    prophet_results,
    arima_results,
    lstm_results
):

    records = []

    # ==========================
    # XGBOOST
    # ==========================

    for result in xgb_results:

        records.append({
            "State": result['state'],
            "Model": "XGBoost",
            "RMSE": result['rmse'],
            "MAPE": result['mape']
        })

    # ==========================
    # PROPHET
    # ==========================

    for result in prophet_results:

        records.append({
            "State": result['state'],
            "Model": "Prophet",
            "RMSE": result['rmse'],
            "MAPE": result['mape']
        })

    # ==========================
    # ARIMA
    # ==========================

    for result in arima_results:

        records.append({
            "State": result['state'],
            "Model": "ARIMA",
            "RMSE": result['rmse'],
            "MAPE": result['mape']
        })

    # ==========================
    # LSTM
    # ==========================

    for result in lstm_results:

        records.append({
            "State": result['state'],
            "Model": "LSTM",
            "RMSE": result['rmse'],
            "MAPE": result['mape']
        })

    results_df = pd.DataFrame(records)

    return results_df


def select_best_model(results_df):

    best_models = (
        results_df
        .sort_values(
            ['State', 'RMSE']
        )
        .groupby('State')
        .first()
        .reset_index()
    )

    return best_models


def save_results(
    results_df,
    best_models
):

    os.makedirs(
        "results",
        exist_ok=True
    )

    results_df.to_csv(
        "results/all_model_results.csv",
        index=False
    )

    best_models.to_csv(
        "results/best_models.csv",
        index=False
    )

    print(
        "\nResults saved successfully!"
    )