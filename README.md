# Stock Forecasting System Using Transformer Networks

## Overview

This project is an end-to-end stock market forecasting system built using Transformer neural networks and Flask. The application retrieves historical market data, generates technical indicators, preprocesses and normalizes features, trains a Transformer-based deep learning model, and serves predictions through a REST API.

The system is designed to demonstrate how modern sequence modeling architectures can be applied to financial time-series forecasting while providing model evaluation metrics, backtesting capabilities, attention visualization, and real-time stock market data integration.

---

## Key Features

### Data Collection
- Retrieves historical stock market data using Yahoo Finance.
- Supports multiple major technology stocks.
- Automatically updates market information when generating predictions.

### Feature Engineering
The preprocessing pipeline generates several technical indicators, including:

- Open, High, Low, Close (OHLC)
- Trading Volume
- Moving Averages
- Relative Strength Index (RSI)
- Additional engineered features for trend analysis

### Transformer-Based Forecasting
- Multi-layer Transformer Encoder architecture.
- Positional Encoding for temporal sequence representation.
- Multi-Head Self-Attention mechanism.
- Deep feature extraction from historical stock sequences.
- Regression head for future price prediction.

### Model Evaluation
- Training and validation loss tracking.
- Evaluation metrics storage.
- Historical performance analysis.
- Prediction error measurement.

### Backtesting Engine
- Runs predictions on unseen test data.
- Compares predicted prices against actual market prices.
- Measures real-world forecasting performance.

### Attention Analysis
- Extracts attention weights from Transformer layers.
- Visualizes which historical timesteps influence predictions most.
- Provides interpretability for model decisions.

### REST API
Provides endpoints for:

- Supported stock listing
- Live stock prices
- Future price prediction
- Model evaluation metrics
- Attention visualization
- Backtesting results

---

## Supported Stocks

The application currently supports:

- AAPL (Apple)
- MSFT (Microsoft)
- NVDA (NVIDIA)
- TSLA (Tesla)
- GOOGL (Alphabet)
- META (Meta)
- AMZN (Amazon)
- NFLX (Netflix)
- AMD (Advanced Micro Devices)
- INTC (Intel)

---

## System Architecture

```text
Yahoo Finance
      │
      ▼
Data Collection
      │
      ▼
Feature Engineering
      │
      ▼
Normalization
      │
      ▼
Sequence Generation
      │
      ▼
Transformer Encoder
      │
      ▼
Prediction Layer
      │
      ▼
Forecast Output
      │
      ├── Backtesting
      ├── Evaluation
      └── Attention Analysis
```

---

## Project Structure

```text
stock/
│
├── backend/
│   ├── app.py
│   ├── routes.py
│   │
│   ├── ml/
│   │   ├── dataset.py
│   │   ├── preprocess.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── models.py
│   │
│   ├── eval_results.json
│   ├── loss_history.json
│   └── transformer_model.pth
│
├── tests/
│   └── test_ml.py
│
├── retrain.py
├── requirements.txt
└── docker-compose.yml
```

---

## Transformer Model Architecture

### Input Layer

Financial features are projected into a higher-dimensional embedding space:

```text
Input Features → Linear Projection → d_model
```

### Positional Encoding

Since Transformers do not inherently understand sequence order, positional encodings are added to preserve temporal relationships.

### Transformer Encoder

The model consists of multiple encoder layers containing:

- Multi-Head Self-Attention
- Feed Forward Networks
- Residual Connections
- Layer Normalization

### Pooling

Sequence representations are aggregated using mean pooling:

```text
Sequence Output → Mean Pooling
```

### Prediction Head

A fully connected regression network produces the final forecast:

```text
Linear → ReLU → Dropout → Linear → Prediction
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/stock_forecast.git

cd stock_forecast
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

### Start Flask Server

```bash
python backend/app.py
```

The application will be available at:

```text
http://localhost:5000
```

---

## Model Training

To retrain the forecasting model:

```bash
python retrain.py
```

Training performs:

1. Data download
2. Feature generation
3. Normalization
4. Sequence creation
5. Transformer training
6. Validation
7. Model checkpoint saving

---

## API Endpoints

### Get Supported Stocks

```http
GET /api/stocks
```

### Get Live Stock Price

```http
GET /api/live-price/<ticker>
```

Example:

```http
GET /api/live-price/AAPL
```

---

### Get Prediction

```http
GET /api/predict/<ticker>
```

Returns:

```json
{
  "ticker": "AAPL",
  "predicted_price": 215.34
}
```

---

### Model Metrics

```http
GET /api/metrics
```

Returns evaluation results and training history.

---

### Backtesting

```http
GET /api/backtest/<ticker>
```

Provides:

- Historical predictions
- Actual prices
- Prediction accuracy metrics

---

### Attention Visualization

```http
GET /api/attention/<ticker>
```

Returns attention weights extracted from Transformer encoder layers.

---

## Evaluation Metrics

The system tracks forecasting performance using:

### Mean Absolute Error (MAE)

Measures average prediction error magnitude.

### Root Mean Squared Error (RMSE)

Penalizes larger prediction errors more heavily.

### Validation Loss

Monitors model generalization during training.

### Historical Prediction Accuracy

Measures consistency over unseen test data.

---

## Technologies Used

### Backend

- Python
- Flask
- Flask-CORS

### Machine Learning

- PyTorch
- NumPy
- Pandas
- Scikit-Learn

### Financial Data

- Yahoo Finance (yfinance)

### Deployment

- Docker
- Gunicorn

---

## Future Improvements

Potential enhancements include:

- Support for additional stock exchanges.
- Multi-step forecasting horizons.
- Probabilistic prediction intervals.
- Sentiment analysis from financial news.
- Economic indicator integration.
- Hyperparameter optimization.
- Advanced Transformer architectures such as:
  - Informer
  - Time Series Transformer
  - Temporal Fusion Transformer
- Real-time streaming predictions.
- Model monitoring and drift detection.
