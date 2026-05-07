import numpy as np
import pandas as pd
import joblib
import os

from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM,
    Dense,
    Dropout
)

from tensorflow.keras.callbacks import (
    EarlyStopping
)


SEQUENCE_LENGTH = 12


def create_sequences(data, seq_length):

    X = []
    y = []

    for i in range(seq_length, len(data)):

        X.append(
            data[i-seq_length:i]
        )

        y.append(
            data[i]
        )

    return np.array(X), np.array(y)


def train_lstm(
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

    train_series = (
        train_state['Total']
        .values
        .reshape(-1, 1)
    )

    val_series = (
        val_state['Total']
        .values
        .reshape(-1, 1)
    )

    # ==========================
    # SCALE DATA
    # ==========================

    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(
        train_series
    )

    val_scaled = scaler.transform(
        val_series
    )

    # ==========================
    # CREATE SEQUENCES
    # ==========================

    X_train, y_train = create_sequences(
        train_scaled,
        SEQUENCE_LENGTH
    )

    X_val, y_val = create_sequences(
        val_scaled,
        SEQUENCE_LENGTH
    )

    # ==========================
    # BUILD MODEL
    # ==========================

    model = Sequential()

    model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(
                X_train.shape[1],
                X_train.shape[2]
            )
        )
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        LSTM(32)
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # ==========================
    # TRAIN MODEL
    # ==========================

    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=16,
        callbacks=[early_stop],
        verbose=0
    )

    # ==========================
    # PREDICT VALIDATION
    # ==========================

    preds = model.predict(
        X_val,
        verbose=0
    )

    preds = scaler.inverse_transform(
        preds
    )

    y_val_actual = scaler.inverse_transform(
        y_val
    )

    # ==========================
    # METRICS
    # ==========================

    mse = mean_squared_error(
        y_val_actual,
        preds
    )

    rmse = mse ** 0.5

    mape = mean_absolute_percentage_error(
        y_val_actual,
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
        f"models/lstm_{state_name}.keras"
    )

    scaler_path = (
        f"models/lstm_scaler_{state_name}.pkl"
    )

    model.save(model_path)

    joblib.dump(
        scaler,
        scaler_path
    )

    return {
        "state": state_name,
        "rmse": rmse,
        "mape": mape,
        "model_path": model_path
    }