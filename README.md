# Stock Price Predictor LSTM 📈 (TradeMind AI)

A professional, high-performance stock price prediction and algorithmic trading system designed for the **Asset Alpha Hackathon**. Our system exploits "Volatility Inflection Nodes" — periods where momentum shifts interact with volume z-scores to signal high-probability moves.

## 🚀 Strategy Overview

The core strategy focuses on detecting predictive patterns within a 15-bar horizon. It leverages a curated set of 80+ technical and microstructure features to identify high-conviction entry and exit points.

### ✨ Key Features

*   **⚡ LSTM/Deep Learning Model**: Capable of learning long-term dependencies in sequence data with improved temporal pattern recognition.
*   **📊 Advanced Feature Engineering**: 80+ features computed in real-time, including RSI, MACD, OBV slopes, Bollinger width, and candle body-to-range ratios.
*   **🛡️ Resilient Trading Agent**: Self-contained executable with auto-discovery of API endpoints, heartbeat monitoring, and robust error handling.
*   **⚖️ Risk Controls**: Optimized entry/exit thresholds, 5-tick cooldown periods to prevent noise looping, and portfolio-aware position sizing.

## 🏗️ Project Structure

```text
stock-price-predictor-lstm/
├── data/                # Market history and training data
├── models/              # Saved model weights (.joblib, .h5)
├── notebooks/           # Research and experimentation
├── agent.py             # Main live trading agent (Production-ready)
├── retrain.py           # Model retraining and optimization script
├── requirements.txt     # Python dependencies
├── .gitignore           # Git exclusion rules
└── README.md            # You are here!
```

## 🛠️ Setup & Usage

1.  **Clone & Install:**
    ```bash
    git clone https://github.com/hunny0025/stock-price-predictor-lstm.git
    cd stock-price-predictor-lstm
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```

2.  **Environment Configuration:**
    Set the following variables before running:
    - `API_URL`: The hackathon backend URL.
    - `TEAM_API_KEY`: Your unique submission key.
    - `TEAM_ENDPOINT`: (Optional) Custom team endpoint.

3.  **Run the Agent:**
    ```powershell
    $env:API_URL="https://algotrading.sanyamchhabra.in"; 
    $env:TEAM_API_KEY="YOUR_KEY"; 
    $env:TEAM_ENDPOINT="/your-endpoint";
    python agent.py
    ```

4.  **Retrain Model:**
    Update your training CSV and run:
    ```bash
    python retrain.py
    ```

## 🧠 Core Strategy Details
- **Pattern Discovery**: Exploits lead-lag relationships between OHLC candle wicks and subsequent returns.
- **Regime Detection**: Adjusts strategy automatically based on market volatility and trend strength.
- **Efficiency**: Optimized for 24/7 stability and network latency resilience.

---
Built with ❤️ for the **Asset Alpha Hackathon**.
