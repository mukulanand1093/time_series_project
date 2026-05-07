# End-to-End Time Series Forecasting System with API

## Overview

This project is a production-style end-to-end time series forecasting system that forecasts the next 8 weeks of sales for each state using multiple forecasting models.

The system:

* Trains multiple forecasting algorithms
* Automatically selects the best-performing model
* Generates future forecasts
* Exposes predictions through a FastAPI REST API
* Supports Docker-based deployment

---

# Features

## Forecasting Models Implemented

### Statistical Models

* ARIMA / SARIMA
* Prophet

### Machine Learning Models

* XGBoost with lag features

### Deep Learning Models

* LSTM Neural Network

---

# Feature Engineering

The project includes advanced time series feature engineering:

* Lag Features

  * t-1
  * t-7
  * t-30

* Rolling Statistics

  * Rolling Mean
  * Rolling Standard Deviation

* Time-Based Features

  * Month
  * Week
  * Day of Week

* Holiday Features

  * Holiday Flags

---

# Model Selection Engine

The system automatically:

* Evaluates all models
* Compares RMSE and MAPE
* Selects the best model for each state
* Saves results for production inference

---

# Tech Stack

## Backend

* Python 3.11
* FastAPI
* Uvicorn

## Forecasting & ML

* XGBoost
* Prophet
* Statsmodels
* TensorFlow / Keras
* Scikit-learn

## Data Processing

* Pandas
* NumPy

## Deployment

* Docker

---

# Project Structure

```bash
forecasting-system/
│
├── api/
│   └── main.py
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── models/
│   └── saved models
│
├── results/
│   ├── all_model_results.csv
│   └── best_models.csv
│
├── src/
│   ├── models/
│   │   ├── xgboost_model.py
│   │   ├── prophet_model.py
│   │   ├── arima_model.py
│   │   └── lstm_model.py
│   │
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── train_test_split.py
│   ├── predict.py
│   ├── prophet_predict.py
│   ├── arima_predict.py
│   ├── lstm_predict.py
│   └── model_selection.py
│
├── train.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

---

# Installation

## Clone Repository

```bash
git clone <your-repo-url>
cd forecasting-system
```

---

# Create Virtual Environment

```bash
py -3.11 -m venv venv
```

---

# Activate Environment

## Windows PowerShell

```bash
.\venv\Scripts\Activate.ps1
```

## Windows CMD

```bash
venv\Scripts\activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Train Models

Run:

```bash
python train.py
```

This will:

* preprocess data
* engineer features
* train all models
* evaluate performance
* select best models
* save trained models

---

# Run FastAPI Server

```bash
python -m uvicorn api.main:app --reload
```

---

# Open Swagger Documentation

Open:

```bash
http://127.0.0.1:8000/docs
```

---

# Forecast API Example

## POST Request

Endpoint:

```bash
POST /forecast
```

Request:

```json
{
  "state": "California",
  "weeks": 8
}
```

Response:

```json
{
  "state": "California",
  "best_model": "Prophet",
  "forecast": [
    {
      "Date": "2025-01-01",
      "Forecast": 12345.67
    }
  ]
}
```

---

# Docker Setup

## Build Docker Image

```bash
docker build -t forecasting-api .
```

---

## Run Docker Container

```bash
docker run -p 8000:8000 forecasting-api
```

---

# API URL

```bash
http://localhost:8000/docs
```

---

# Evaluation Metrics

The project evaluates forecasting performance using:

* RMSE (Root Mean Squared Error)
* MAPE (Mean Absolute Percentage Error)

---

# Future Improvements

Possible production improvements:

* MLflow integration
* CI/CD pipelines
* AWS deployment
* Retraining pipelines
* Monitoring and logging
* Ensemble forecasting
* Hyperparameter tuning
* Optuna optimization

---

# Author

Mukul Anand

Data Scientist / ML Engineer

---

# License

This project is for educational and portfolio purposes.

---


# Final Result

Your complete forecasting system will now be available on GitHub with:

* production-grade forecasting pipeline
* API backend
* Docker support
* multiple forecasting models
* automatic model selection
