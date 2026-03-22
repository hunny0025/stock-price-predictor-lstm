"""
retrain.py — Improved model training with:
  1. Forward-window labels  (not next-tick)
  2. 5 new high-signal features
  3. Class weight balancing  (stops model predicting HOLD 90%)
  4. Time-weighted training  (recent data matters more)
  5. Threshold tuning on validation data
"""

import os, sys, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DATA_PATH   = r"C:\Users\HP\Downloads\asset_alpha_training.csv"
MODEL_DIR   = r"C:\Users\HP\OneDrive\Documents\algo-trading-bot\models"
LABEL_THRESHOLD = 0.002   # 0.2% move = signal. Adjust based on asset volatility.
HOLD_WINDOW     = 10      # look N ticks forward for label
# ─────────────────────────────────────────────────────────────────────────────


# ── 1. FEATURE ENGINEERING (same as agent.py + 5 new features) ───────────────
def engineer_features(df):
    out = df.copy()
    c = out['Close'].values
    o = out['Open'].values
    h = out['High'].values
    l = out['Low'].values
    v = out['Volume'].values

    def _div(a, b, fill=0.0): return np.where(b != 0, a / b, fill)

    # ── Existing features (keep identical to agent.py) ────────────────────
    lret = np.diff(np.log(np.maximum(c, 1e-10)), prepend=0)
    out['log_return'] = lret
    out['price_accel'] = lret - pd.Series(lret).shift(1).fillna(0).values

    for lag in [1, 3, 5, 10]:
        out[f'close_lag_{lag}']  = pd.Series(c).shift(lag).values
        out[f'return_lag_{lag}'] = pd.Series(lret).shift(lag).values
        out[f'volume_lag_{lag}'] = pd.Series(v).shift(lag).values
        out[f'roc_{lag}'] = _div(c - pd.Series(c).shift(lag).values,
                                  np.abs(pd.Series(c).shift(lag).values))

    for w in [5, 10, 20, 60]:
        rm = pd.Series(c).rolling(w).mean().values
        rs = pd.Series(c).rolling(w).std().values
        out[f'roll_mean_{w}'] = rm
        out[f'roll_std_{w}']  = rs
        out[f'price_vs_mean_{w}'] = _div(c - rm, rm)

    for w in [20, 30, 60]:
        rm = pd.Series(c).rolling(w).mean().values
        rs = pd.Series(c).rolling(w).std().values
        out[f'zscore_{w}'] = _div(c - rm, rs)

    # RSI
    delta = np.diff(c, prepend=c[0])
    g  = np.where(delta > 0, delta, 0.0)
    ls = np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(g).ewm(com=13, adjust=False).mean().values
    al = pd.Series(ls).ewm(com=13, adjust=False).mean().values
    out['rsi_14'] = 100.0 - (100.0 / (1.0 + _div(ag, al, fill=100.0)))

    # MACD
    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean().values
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean().values
    macd  = ema12 - ema26
    sig   = pd.Series(macd).ewm(span=9, adjust=False).mean().values
    out['macd_line']   = macd
    out['macd_signal'] = sig
    out['macd_hist']   = macd - sig
    out['macd_norm']   = _div(macd, c)

    # ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)),
                                       np.abs(l - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(14).mean().values
    out['atr_14']  = atr
    out['atr_pct'] = _div(atr, c)

    # Volatility
    rv5  = pd.Series(lret).rolling(5).std().values
    rv20 = pd.Series(lret).rolling(20).std().values
    out['rolling_vol_5']   = rv5
    out['rolling_vol_20']  = rv20
    out['vol_ratio_5_20']  = _div(rv5, rv20)
    out['vol_zscore']      = _div(rv5 - rv20, rv20)
    out['vol_ratio_10']    = _div(pd.Series(v).values,
                                   pd.Series(v).rolling(10).mean().values)
    out['vol_ratio_20']    = _div(pd.Series(v).values,
                                   pd.Series(v).rolling(20).mean().values)
    out['volume_change']   = pd.Series(v).pct_change().fillna(0).values
    out['volume_log']      = np.log1p(v)

    # OBV slope
    obv  = (np.sign(lret) * v).cumsum()
    out['obv_slope']      = pd.Series(obv).diff(5).fillna(0).values
    out['obv_slope_norm'] = _div(out['obv_slope'].values, v)
    out['vol_price_div']  = out['vol_ratio_10'].values * out['log_return'].values

    # Bollinger
    rm20 = pd.Series(c).rolling(20).mean().values
    rs20 = pd.Series(c).rolling(20).std().values
    bb_u = rm20 + 2 * rs20
    bb_l = rm20 - 2 * rs20
    out['bb_pct']       = _div(c - bb_l, bb_u - bb_l)
    out['bb_width_norm']= _div(bb_u - bb_l, rm20)
    out['bb_squeeze']   = (rv5 < pd.Series(rv5).rolling(20).mean().values).astype(float)

    # VWAP proxy
    vwap = _div((h + l + c) / 3 * v, v)
    vwap_ma = pd.Series(vwap).rolling(20).mean().values
    out['price_vs_vwap'] = _div(c - vwap_ma, vwap_ma)

    # SMA relationships
    sma5  = pd.Series(c).rolling(5).mean().values
    sma10 = pd.Series(c).rolling(10).mean().values
    sma20 = pd.Series(c).rolling(20).mean().values
    sma50 = pd.Series(c).rolling(50).mean().values
    out['price_vs_sma20']  = _div(c - sma20, sma20)
    out['price_vs_sma50']  = _div(c - sma50, sma50)
    out['sma5_vs_sma20']   = _div(sma5 - sma20, sma20)
    out['sma10_vs_sma20']  = _div(sma10 - sma20, sma20)
    out['sma20_vs_sma50']  = _div(sma20 - sma50, sma50)

    # Candle patterns
    body  = np.abs(c - o)
    rng   = np.maximum(h - l, 1e-10)
    out['candle_body_pct']  = _div(body, rng)
    out['upper_wick_pct']   = _div(h - np.maximum(c, o), rng)
    out['lower_wick_pct']   = _div(np.minimum(c, o) - l, rng)
    out['bullish_candle']   = (c > o).astype(float)
    out['gap_pct']          = _div(o - np.roll(c, 1), np.roll(c, 1))
    out['close_position']   = _div(c - l, h - l)

    # Regime
    adx_proxy = pd.Series(np.abs(lret)).rolling(14).mean().values
    out['regime_trend'] = (adx_proxy > np.quantile(adx_proxy[~np.isnan(adx_proxy)], 0.6)).astype(float)
    out['regime_chop']  = 1 - out['regime_trend'].values

    # Stochastic
    low14  = pd.Series(l).rolling(14).min().values
    high14 = pd.Series(h).rolling(14).max().values
    k = _div(c - low14, high14 - low14) * 100
    d = pd.Series(k).rolling(3).mean().values
    out['stoch_k']    = k
    out['stoch_d']    = d
    out['stoch_diff'] = k - d

    # Williams %R
    out['williams_r'] = _div(high14 - c, high14 - low14) * -100

    # CCI
    tp   = (h + l + c) / 3
    sma20_tp = pd.Series(tp).rolling(20).mean().values
    mad  = pd.Series(tp).rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True).values
    out['cci_20'] = _div(tp - sma20_tp, 0.015 * mad)

    # % from highs/lows
    for w in [10, 20]:
        hi = pd.Series(h).rolling(w).max().values
        lo = pd.Series(l).rolling(w).min().values
        out[f'pct_from_high_{w}'] = _div(c - hi, hi)
        out[f'pct_from_low_{w}']  = _div(c - lo, lo)

    # ── 2. NEW HIGH-SIGNAL FEATURES ──────────────────────────────────────────
    # RSI divergence — price rising but RSI flat = weakening move
    rsi_s = pd.Series(out['rsi_14'].values)
    out['rsi_divergence'] = out['log_return'].values - (rsi_s.diff().fillna(0).values / 100)

    # Volume-weighted momentum — momentum only counts when volume backs it
    out['vol_mom'] = out['log_return'].values * out['vol_ratio_10'].values

    # Consecutive candle direction — trend persistence signal
    signs = pd.Series(np.sign(lret))
    streak = signs.groupby((signs.diff() != 0).cumsum()).cumcount() + 1
    out['candle_streak'] = streak.values * np.sign(lret)

    # Price position within recent range (0 = at low, 1 = at high)
    hi20 = pd.Series(h).rolling(20).max().values
    lo20 = pd.Series(l).rolling(20).min().values
    out['range_position'] = _div(c - lo20, hi20 - lo20)

    # Momentum acceleration
    out['mom_accel']   = lret - pd.Series(lret).shift(1).fillna(0).values
    out['mom_accel_5'] = lret - pd.Series(lret).shift(5).fillna(0).values

    return out


# ── 2. FORWARD-WINDOW LABELS ──────────────────────────────────────────────────
def make_labels(closes, threshold=LABEL_THRESHOLD, window=HOLD_WINDOW):
    print(f"  Labeling with forward window={window}, threshold={threshold:.3f}")
    labels = []
    n = len(closes)
    for i in range(n):
        if i + window >= n:
            labels.append(1)   # HOLD at end of data
            continue
        future    = closes[i+1 : i+window+1]
        max_gain  = (max(future) - closes[i]) / closes[i]
        max_loss  = (min(future) - closes[i]) / closes[i]
        if max_gain > threshold:
            labels.append(0)   # BUY
        elif max_loss < -threshold:
            labels.append(2)   # SELL
        else:
            labels.append(1)   # HOLD
    return np.array(labels)


# ── 3. THRESHOLD TUNING ───────────────────────────────────────────────────────
def tune_thresholds(model, X_val, y_val, prices_val):
    print("\nTuning thresholds on validation set...")
    probs = model.predict_proba(X_val)
    best_pnl, best_buy_t, best_sell_t = -999, 0.35, 0.35

    for buy_t in np.arange(0.25, 0.65, 0.05):
        for sell_t in np.arange(0.25, 0.65, 0.05):
            cash, shares, nw_series = 100_000.0, 0, []
            for i in range(len(probs)):
                price = prices_val[i]
                if shares == 0 and probs[i, 0] >= buy_t:
                    qty   = int(cash * 0.95 / price)
                    cash -= qty * price
                    shares = qty
                elif shares > 0 and probs[i, 2] >= sell_t:
                    cash  += shares * price
                    shares = 0
                nw_series.append(cash + shares * price)

            final_pnl = (nw_series[-1] / 100_000 - 1) * 100
            if final_pnl > best_pnl:
                best_pnl     = final_pnl
                best_buy_t   = buy_t
                best_sell_t  = sell_t

    print(f"  Best thresholds: buy_t={best_buy_t:.2f}, sell_t={best_sell_t:.2f}, val_pnl={best_pnl:.2f}%")
    return round(float(best_buy_t), 2), round(float(best_sell_t), 2)


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("RETRAIN — improved labels, features, weights, thresholds")
    print("=" * 60)

    # Load data
    print(f"\nLoading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df):,} rows loaded")
    print(f"  Price range: {df['Close'].min():.2f} – {df['Close'].max():.2f}")

    # Engineer features
    print("\nEngineering features...")
    df_f = engineer_features(df)

    # Build feature list (existing + 5 new)
    existing_features = [
        "log_return","price_accel",
        "close_lag_1","return_lag_1","volume_lag_1",
        "close_lag_3","return_lag_3","volume_lag_3",
        "close_lag_5","return_lag_5","volume_lag_5",
        "close_lag_10","return_lag_10","volume_lag_10",
        "roll_mean_5","roll_std_5","price_vs_mean_5",
        "roll_mean_10","roll_std_10","price_vs_mean_10",
        "roll_mean_20","roll_std_20","price_vs_mean_20",
        "roll_mean_60","roll_std_60","price_vs_mean_60",
        "zscore_20","zscore_30","zscore_60",
        "roc_1","roc_3","roc_5","roc_10",
        "rsi_14","macd_line","macd_signal","macd_hist","macd_norm",
        "atr_14","atr_pct","rolling_vol_5","rolling_vol_20","vol_ratio_5_20",
        "vol_zscore","vol_ratio_10","vol_ratio_20","volume_change","volume_log",
        "obv_slope","obv_slope_norm","vol_price_div",
        "bb_pct","bb_width_norm","bb_squeeze","price_vs_vwap",
        "price_vs_sma20","price_vs_sma50","sma5_vs_sma20","sma10_vs_sma20","sma20_vs_sma50",
        "candle_body_pct","upper_wick_pct","lower_wick_pct","bullish_candle",
        "gap_pct","close_position","regime_trend","regime_chop",
        "stoch_k","stoch_d","stoch_diff","williams_r","cci_20",
        "pct_from_high_10","pct_from_low_10","pct_from_high_20","pct_from_low_20",
    ]
    new_features = [
        "rsi_divergence","vol_mom","candle_streak","range_position",
        "mom_accel","mom_accel_5",
    ]
    all_features = existing_features + new_features
    all_features = [f for f in all_features if f in df_f.columns]
    print(f"  Total features: {len(all_features)} ({len(new_features)} new)")

    # Labels — forward window (improvement 1)
    print("\nGenerating labels...")
    labels = make_labels(df['Close'].values)
    label_counts = {0: int((labels==0).sum()), 1: int((labels==1).sum()), 2: int((labels==2).sum())}
    print(f"  BUY={label_counts[0]:,}  HOLD={label_counts[1]:,}  SELL={label_counts[2]:,}")

    # Align
    df_f['label'] = labels
    df_clean = df_f[all_features + ['label']].dropna()
    X = df_clean[all_features].values.astype(np.float32)
    y = df_clean['label'].values.astype(int)
    prices = df['Close'].values[df_f.dropna(subset=all_features).index][:len(y)]

    # Train/val split (keep time order)
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    prices_val = prices[split:]
    print(f"\n  Train: {len(X_train):,}   Val: {len(X_val):,}")

    # Scaler
    print("\nFitting scaler...")
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    # Class weights (improvement 3)
    classes = np.array([0, 1, 2])
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    cw = {0: weights[0], 1: weights[1], 2: weights[2]}
    sample_weights_cls = np.array([cw[yi] for yi in y_train])
    print(f"  Class weights: BUY={cw[0]:.2f}  HOLD={cw[1]:.2f}  SELL={cw[2]:.2f}")

    # Time weights (improvement 4) — recent rows matter more
    n = len(X_train)
    time_w = np.exp(np.linspace(0, 2, n))
    time_w /= time_w.sum()
    time_w *= n

    # Combined weight: class × time
    final_weights = sample_weights_cls * time_w
    final_weights /= final_weights.mean()  # normalize to mean=1

    # Train model (improvement 3+4 applied via sample_weight)
    print("\nTraining RandomForest...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=20,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42,
        class_weight='balanced',   # also set here as a baseline
    )
    model.fit(X_train_s, y_train, sample_weight=final_weights)

    # Quick validation accuracy
    from sklearn.metrics import classification_report
    y_pred = model.predict(X_val_s)
    print("\nValidation report:")
    print(classification_report(y_val, y_pred, target_names=['BUY','HOLD','SELL']))

    # Threshold tuning (improvement 5)
    best_buy_t, best_sell_t = tune_thresholds(model, X_val_s, y_val, prices_val)

    # Save
    print("\nSaving model, scaler, feature_names...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model,  os.path.join(MODEL_DIR, 'trading_model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))

    meta = {
        "feature_names":  all_features,
        "n_features":     len(all_features),
        "buy_threshold":  best_buy_t,
        "sell_threshold": best_sell_t,
        "conf_margin":    0.0,
        "vol_pct_thresh": 0.0,
        "cooldown":       2,
        "best_horizon":   HOLD_WINDOW,
        "optimized":      True
    }
    with open(os.path.join(MODEL_DIR, 'feature_names.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ DONE. New model saved.")
    print(f"   Features: {len(all_features)} (was 77)")
    print(f"   buy_threshold:  {best_buy_t}")
    print(f"   sell_threshold: {best_sell_t}")
    print(f"   Restart agent.py to use the new model.")
    print("=" * 60)


if __name__ == "__main__":
    main()
