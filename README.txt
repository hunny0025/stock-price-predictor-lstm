ASSET ALPHA — HACKATHON SUBMISSION (TradeMind AI)
================================================

STRATEGY DESCRIPTION
--------------------
Our system uses a LightGBM classification model trained on a curated set 
of 77 technical and microstructure features. The strategy focuses on 
detecting "Volatility Inflection Nodes" — periods where momentum shifts 
interact with volume z-scores to signal high-probability moves within a 
15-bar horizon.

CORE COMPONENTS
---------------
1. PATTERN DISCOVERY:
   The dataset contains hidden predictive power in the lead-lag 
   relationships between OHLC wick ratios and subsequent 5-15 bar returns. 
   Our model exploits these using rolling z-scores and regime detection.

2. FEATURE ENGINEERING:
   The agent computes 77 features in real-time, including:
   - Momentum: RSI, MACD, and customized ROC windows.
   - Volatility: ATR relative to price and Bollinger Band width.
   - Lag: Time-delayed snapshots of returns and volume.
   - Microstructure: Candle body-to-range ratios.

3. RISK CONTROLS:
   - Optimized Thresholds: High-conviction entry/exit triggers (Buy > 0.35).
   - Cooldown Periods: A 5-tick lock-out following any trade to prevent 
     noise looping.
   - Position Sizing: Portfolio-aware sizing adjusted for cash availability.
   - Drawdown Protection: Robust error handling and clean termination logic.

SUBMISSION REQUIREMENTS
-----------------------
The agent reads API_URL and TEAM_API_KEY from environment variables as 
requested. It is a single, self-contained executable designed for 24/7 
stability.

RUNNING THE AGENT
-----------------
Set variables and run:
$env:API_URL="https://algotrading.sanyamchhabra.in"; 
$env:TEAM_API_KEY="YOUR_KEY"; 
python agent.py
