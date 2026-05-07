import xgboost as xgb

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error
)

import joblib
import os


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


TARGET = 'Total'


def train_xgboost(train_df, val_df, state_name):

    # Filter state data
    train_state = train_df[
        train_df['State'] == state_name
    ]

    val_state = val_df[
        val_df['State'] == state_name
    ]

    # Features & target
    X_train = train_state[FEATURES]
    y_train = train_state[TARGET]

    X_val = val_state[FEATURES]
    y_val = val_state[TARGET]

    # Model
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    # Train
    model.fit(X_train, y_train)

    # Predict
    preds = model.predict(X_val)

    # Metrics
    mse = mean_squared_error(
        y_val,
        preds
    )

    rmse = mse ** 0.5

    mape = mean_absolute_percentage_error(
        y_val,
        preds
    )

    # Save model
    os.makedirs("models", exist_ok=True)

    model_path = f"models/xgboost_{state_name}.pkl"

    joblib.dump(model, model_path)

    return {
        "state": state_name,
        "rmse": rmse,
        "mape": mape,
        "model_path": model_path
    }