"""
agent.py — High-Performance Trading Agent for Asset Alpha Hackathon.
Self-contained, resilient, self-discovering, and optimized for maximum portfolio growth.
"""

import os, sys, time, json, math, logging, warnings
from collections import deque
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import joblib
except ImportError:
    joblib = None

warnings.filterwarnings('ignore')

# 1. LOGGING & CONFIG
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    handlers=[logging.StreamHandler()]
)
log = logging.getLogger("agent")

# Strictly environment driven
API_BASE = os.getenv("API_URL", "")
TEAM_KEY = os.getenv("TEAM_API_KEY", "")
TEAM_ENDPOINT = os.getenv("TEAM_ENDPOINT", "")

if not API_BASE or not TEAM_KEY:
    log.error("CRITICAL: API_URL or TEAM_API_KEY environment variables are missing!")
    sys.exit(1)

# Remove trailing slash from API_BASE if present
if API_BASE.endswith('/'): API_BASE = API_BASE[:-1]

# 2. API CLIENT
def _create_session():
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
    s.mount("http://", HTTPAdapter(max_retries=retries))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers.update({"X-API-Key": TEAM_KEY})
    return s

_session = _create_session()

def _api_call(method, url, **kwargs):
    try:
        r = _session.request(method, url, timeout=10, **kwargs)
        if r.status_code == 200: return r.json(), r.status_code
        if r.status_code == 429:
            log.warning("Rate limit (429) hit. Backing off...")
            time.sleep(2); return None, r.status_code
        return None, r.status_code
    except Exception as e:
        log.error("API %s request failed on %s: %s", method, url, e)
        return None, 0

# 3. FEATURE PIPELINE (Self-contained)
def engineer_features_live(df):
    """Identical logic to training pipeline."""
    out = df.copy()
    c, o, h, l, v = out['Close'].values, out['Open'].values, out['High'].values, out['Low'].values, out['Volume'].values
    
    def _div(a, b, fill=0.0): return np.where(b != 0, a / b, fill)
    
    # Lags
    lret = np.diff(np.log(np.maximum(c, 1e-10)), prepend=0)
    out['log_return'] = lret
    out['price_accel'] = lret - pd.Series(lret).shift(1).fillna(0).values
    
    for lag in [1, 3, 5, 10]:
        out[f'close_lag_{lag}'] = pd.Series(c).shift(lag).values
        out[f'return_lag_{lag}'] = pd.Series(lret).shift(lag).values
        out[f'volume_lag_{lag}'] = pd.Series(v).shift(lag).values
        out[f'roc_{lag}'] = _div(c - pd.Series(c).shift(lag).values, np.abs(pd.Series(c).shift(lag).values))
        
    for w in [5, 10, 20, 60]:
        rm = pd.Series(c).rolling(w).mean().values
        rs = pd.Series(c).rolling(w).std().values
        out[f'roll_mean_{w}'] = rm
        out[f'roll_std_{w}'] = rs
        out[f'price_vs_mean_{w}'] = _div(c - rm, rm)

    for w in [20, 30, 60]:
        rm = pd.Series(c).rolling(w).mean().values
        rs = pd.Series(c).rolling(w).std().values
        out[f'zscore_{w}'] = _div(c - rm, rs)

    # RSI
    delta = np.diff(c, prepend=c[0])
    g, ls = np.where(delta > 0, delta, 0.0), np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(g).ewm(com=13, adjust=False).mean().values
    al = pd.Series(ls).ewm(com=13, adjust=False).mean().values
    out['rsi_14'] = 100.0 - (100.0 / (1.0 + _div(ag, al, fill=100.0)))
    
    # MACD
    e12, e26 = pd.Series(c).ewm(span=12).mean(), pd.Series(c).ewm(span=26).mean()
    m_line = e12 - e26
    m_sig = m_line.ewm(span=9).mean()
    out['macd_line'], out['macd_signal'], out['macd_hist'] = m_line.values, m_sig.values, (m_line - m_sig).values
    out['macd_norm'] = _div(m_line - m_sig, np.abs(e26))
    
    # Volatility
    tr = np.maximum(h - l, np.maximum(np.abs(h - pd.Series(c).shift(1).fillna(c[0]).values), np.abs(l - pd.Series(c).shift(1).fillna(c[0]).values)))
    atr = pd.Series(tr).ewm(span=14).mean().values
    out['atr_14'], out['atr_pct'] = atr, _div(atr, c)
    v5, v20 = pd.Series(c).rolling(5).std().values, pd.Series(c).rolling(20).std().values
    out['rolling_vol_5'], out['rolling_vol_20'] = v5, v20
    out['vol_ratio_5_20'] = _div(v5, v20)
    out['vol_zscore'] = _div(atr - pd.Series(atr).rolling(10).mean().values, pd.Series(atr).rolling(10).std().values)
    
    # Volume
    out['vol_ratio_10'] = _div(v, pd.Series(v).rolling(10).mean().values)
    out['vol_ratio_20'] = _div(v, pd.Series(v).rolling(20).mean().values)
    out['volume_change'], out['volume_log'] = pd.Series(v).pct_change().fillna(0).values, np.log1p(v)
    obv = np.cumsum(v * np.sign(np.diff(c, prepend=c[0])))
    out['obv_slope'], out['obv_slope_norm'] = pd.Series(obv).diff(5).fillna(0).values, _div(pd.Series(obv).diff(5).values, pd.Series(obv).rolling(20).std().values)
    out['vol_price_div'] = _div(out['vol_ratio_10'].values, 1.0 + np.abs(pd.Series(c).pct_change(5).fillna(0).values) * 100.0)
    
    # BB / VWAP
    bm, bs = pd.Series(c).rolling(20).mean().values, pd.Series(c).rolling(20).std().values
    bw = (bm + 2*bs) - (bm - 2*bs)
    out['bb_pct'], out['bb_width_norm'] = _div(c - (bm - 2*bs), bw), _div(bw, bm)
    out['bb_squeeze'] = (bw < pd.Series(bw).rolling(20).mean().values).astype(float)
    tp = (h + l + c) / 3.0
    vsum, vden = pd.Series(tp * v).rolling(30).sum().values, pd.Series(v).rolling(30).sum().values
    vwap = _div(vsum, vden)
    out['price_vs_vwap'] = _div(c - vwap, vwap)
    
    # SMA / Micro
    for w in [5, 10, 20, 50]: out[f'sma_{w}'] = pd.Series(c).rolling(w).mean().values
    s5, s10, s20, s50 = out['sma_5'].values, out['sma_10'].values, out['sma_20'].values, out['sma_50'].values
    out['price_vs_sma20'], out['price_vs_sma50'] = _div(c - s20, s20), _div(c - s50, s50)
    out['sma5_vs_sma20'], out['sma10_vs_sma20'], out['sma20_vs_sma50'] = _div(s5-s20, s20), _div(s10-s20, s20), _div(s20-s50, s50)
    cr = np.maximum(h - l, 1e-10)
    out['candle_body_pct'], out['upper_wick_pct'], out['lower_wick_pct'] = np.abs(c-o)/cr, (h - np.maximum(o,c))/cr, (np.minimum(o,c)-l)/cr
    out['bullish_candle'], out['gap_pct'], out['close_position'] = (c>o).astype(float), _div(o - pd.Series(c).shift(1).fillna(c[0]).values, pd.Series(c).shift(1).fillna(c[0]).values), _div(c-l, cr)
    out['regime_trend'] = ((s5>s20)&(s20>s50)).astype(float) - ((s5<s20)&(s20<s50)).astype(float)
    out['regime_chop'] = (out['vol_ratio_5_20'] < 0.8).astype(float)
    
    # Oscillators
    l14, h14 = pd.Series(l).rolling(14).min().values, pd.Series(h).rolling(14).max().values
    sk = _div(c-l14, h14-l14) * 100.0
    out['stoch_k'], out['stoch_d'], out['stoch_diff'] = sk, pd.Series(sk).rolling(3).mean().values, sk - pd.Series(sk).rolling(3).mean().values
    out['williams_r'] = _div(h14-c, h14-l14) * -100.0
    tp_ma20 = pd.Series(tp).rolling(20).mean().values
    tp_mad = pd.Series(tp).rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True).values
    out['cci_20'] = _div(tp - tp_ma20, 0.015 * tp_mad)
    for w in [10, 20]:
        out[f'pct_from_high_{w}'] = _div(c - pd.Series(h).rolling(w).max().values, pd.Series(h).rolling(w).max().values)
        out[f'pct_from_low_{w}'] = _div(c - pd.Series(l).rolling(w).min().values, pd.Series(l).rolling(w).min().values)
    
    return out

# 4. CORE AGENT LOGIC
class Agent:
    def __init__(self):
        self._load_brain()
        self.tick = 0
        self.last_trade_tick = -999
        self.last_entry_tick = -999
        self.working_endpoint = None
        self.edge_buffer = []
        self.price_buffer = []
        self.last_signal = ""
        self.repeat_count = 0
        # ── NEW: track entry price for trailing-stop logic ──
        self.entry_price = None
        self.peak_price = None          # highest price seen since entry
        
    def _load_brain(self):
        try:
            p = os.path.dirname(os.path.abspath(__file__))
            self.model = joblib.load(os.path.join(p, "models", "trading_model.joblib"))
            self.scaler = joblib.load(os.path.join(p, "models", "scaler.joblib"))
            with open(os.path.join(p, "models", "feature_names.json")) as f:
                self.meta = json.load(f)
            self.feat_names = self.meta.get('feature_names', [])
            # Compat: sklearn >=1.0 uses n_features_in_, older uses n_features_
            if not hasattr(self.model, 'n_features_'):
                self.model.n_features_ = self.model.n_features_in_
            log.info("Model Loaded. Expected features: %d", self.model.n_features_)
        except Exception as e:
            log.error("Brain failed to load: %s. Exiting.", e)
            sys.exit(1)

    def _validate_candle_data(self, data):
        """Validates and normalizes market data to a DataFrame."""
        if isinstance(data, dict):
            data = data.get('history') or data.get('data') or [data]
        elif not isinstance(data, list):
            return None
        
        if not data: return None
            
        df = pd.DataFrame(data)
        
        mapping = {'open':'Open','high':'High','low':'Low','close':'Close','volume':'Volume','price':'Close'}
        for k, v in mapping.items():
            if k in df.columns and v not in df.columns: df[v] = df[k]
            
        if df.shape[1] >= 6 and 'Close' not in df.columns:
            df.columns = ['Time','Open','High','Low','Close','Volume'] + list(df.columns[6:])
            
        req = ['Open', 'High', 'Low', 'Close', 'Volume']
        if all(c in df.columns for c in req):
            return df[req].astype(float)
        return None

    def startup_checks(self):
        log.info("--- STARTUP: DISCOVERING ENDPOINTS ---")
        
        candidates = ["/klines", "/candles", "/market", "/price", "/data", "/ticker", "/api/history", "/api/price"]
        market_df = None
        
        for ep in candidates:
            log.info("Probing market endpoint: %s", ep)
            data, status = _api_call("GET", f"{API_BASE}{ep}")
            if status == 200 and data is not None:
                market_df = self._validate_candle_data(data)
                if market_df is not None:
                    self.working_endpoint = ep
                    log.info("=> Working endpoint found: %s", ep)
                    break
        
        if not self.working_endpoint or market_df is None:
            log.error("CRITICAL: No working market endpoint found returning valid OHLCV JSON.")
            sys.exit(1)
            
        team_ep = TEAM_ENDPOINT if TEAM_ENDPOINT else "/api"
        log.info("--- STARTUP: TESTING TEAM ENDPOINT (%s) ---", team_ep)
        
        port_data, p_status = _api_call("GET", f"{API_BASE}{team_ep}/portfolio")
        if p_status == 200:
            log.info("=> Portfolio API OK. Balance: %s", port_data.get('net_worth', port_data.get('balance', 'Unknown')))
        else:
            log.warning("=> Portfolio API returned '%s' (Status %d)", port_data, p_status)
            
        bal_data, b_status = _api_call("GET", f"{API_BASE}{team_ep}/balance")
        if b_status == 200:
            log.info("=> Balance API OK. Data: %s", bal_data)
        elif b_status != 404:
            log.warning("=> Balance API returned Status %d", b_status)

        log.info("--- STARTUP: FEATURE PIPELINE TEST ---")
        if len(market_df) < 100:
            pad = pd.concat([market_df.iloc[[0]]]*100, ignore_index=True)
            market_df = pd.concat([pad, market_df], ignore_index=True)
            
        df_feats = engineer_features_live(market_df)
        for col in self.feat_names:
            if col not in df_feats.columns:
                df_feats[col] = 0
        df_feats = df_feats[self.feat_names]
        
        log.info("Feature count generated: %d", len(df_feats.columns))
        match = (len(df_feats.columns) == self.model.n_features_)
        log.info("Feature count matches model.n_features_: %s (%d vs %d)", 
                 match, len(df_feats.columns), self.model.n_features_)
                 
        if not match:
            log.error("CRITICAL: Feature mismatch preventing startup.")
            sys.exit(1)

        log.info("--- STARTUP: MODEL PREDICTION TEST ---")
        X = df_feats[self.feat_names].tail(1).fillna(0).values.astype(np.float32)
        X_s = self.scaler.transform(X)
        probs = self.model.predict_proba(X_s)[0]
        
        log.info("Prediction Probabilities: BUY=%.4f HOLD=%.4f SELL=%.4f", probs[0], probs[1], probs[2])
        
        buy_t = self.meta.get('buy_threshold', 0.35)
        sell_t = self.meta.get('sell_threshold', 0.50)
        
        signal = "HOLD"
        if probs[0] >= buy_t: signal = "BUY"
        elif probs[2] >= sell_t: signal = "SELL"
        log.info("Initial Trade Signal: %s", signal)

        log.info("====================================")
        log.info("MODEL READY")
        log.info("API READY")
        log.info("FEATURE PIPELINE READY")
        log.info("TRADING AGENT STARTING")
        log.info("====================================")

    def run(self):
        self.startup_checks()
        team_ep = TEAM_ENDPOINT if TEAM_ENDPOINT else "/api"
        
        while True:
            try:
                start_time = time.time()
                self.tick += 1
                
                market_data, m_status = _api_call("GET", f"{API_BASE}{self.working_endpoint}")
                port_data, p_status = _api_call("GET", f"{API_BASE}{team_ep}/portfolio")
                
                if m_status != 200 or not market_data:
                    log.warning("Market data unavailable. Skipping tick...")
                elif p_status != 200 or not port_data:
                    log.warning("Portfolio data unavailable. Skipping tick...")
                else:
                     market_df = self._validate_candle_data(market_data)
                     if market_df is not None:
                        self._trade_logic(market_df, port_data, team_ep)
                
                elapsed = time.time() - start_time
                time.sleep(max(1, 10 - elapsed))
                
            except KeyboardInterrupt:
                log.info("Shutdown signal received. Exiting...")
                break
            except Exception as e:
                log.error("Fatal in main loop: %s", e)
                time.sleep(5)

    def _trade_logic(self, df, port, team_ep):
        # Portfolio Safety Check
        if not port or ('net_worth' not in port and 'balance' not in port):
            log.warning("Portfolio data missing or invalid. Skipping tick.")
            return

        # Features
        if len(df) < 100:
            pad = pd.concat([df.iloc[[0]]]*100, ignore_index=True)
            df = pd.concat([pad, df], ignore_index=True)
            
        df_f = engineer_features_live(df)
        
        for col in self.feat_names:
            if col not in df_f.columns:
                df_f[col] = 0
        df_f = df_f[self.feat_names]
        
        if len(df_f.columns) != self.model.n_features_:
            log.warning("Feature mismatch (Expected %d, got %d). Skipping tick.", self.model.n_features_, len(df_f.columns))
            return

        # Model Prediction
        X = df_f[self.feat_names].tail(1).fillna(0).values.astype(np.float32)
        X_s = self.scaler.transform(X)
        probs = self.model.predict_proba(X_s)[0]
        
        buy_prob = probs[0]
        sell_prob = probs[2]
        edge = buy_prob - sell_prob
        
        price = df.iloc[-1]['Close']
        prev_price = df.iloc[-2]['Close'] if len(df) > 1 else price
        # ── CHANGE 1: pct-based momentum (price-level agnostic) ──
        momentum_pct = (price - prev_price) / prev_price if prev_price != 0 else 0.0

        # Portfolio State
        nw = port.get('net_worth', port.get('balance', 0))
        cash = port.get('cash', nw)
        shares = port.get('shares', port.get('positions', 0))
        has_position = shares > 0

        # ── CHANGE 2: edge smoothing window 5 → 10 (less noise, still responsive) ──
        self.edge_buffer.append(edge)
        if len(self.edge_buffer) > 10:
            self.edge_buffer.pop(0)
        edge_avg = sum(self.edge_buffer) / len(self.edge_buffer)
        
        # Burst detection (pct-based, unchanged)
        self.price_buffer.append(price)
        if len(self.price_buffer) > 5:
            self.price_buffer.pop(0)
        ref_price = self.price_buffer[0] if len(self.price_buffer) == 5 else price
        burst_pct = (price - ref_price) / ref_price if ref_price != 0 else 0

        # ── CHANGE 3: track peak price for trailing stop ──
        if has_position:
            if self.entry_price is None:
                self.entry_price = price          # recover if agent restarted mid-position
            if self.peak_price is None or price > self.peak_price:
                self.peak_price = price
        else:
            self.entry_price = None
            self.peak_price = None

        # ── Thresholds ──────────────────────────────────────────────────────────
        BURST_TH        = 0.0003    # 0.03% move over 5 ticks → burst signal
        EDGE_AVG_TH     = 0.004     # lowered for earlier entry (was 0.005)
        EDGE_SPIKE_TH   = 0.007
        # ── CHANGE 5: momentum confirmation gate removed from burst path;
        #    only used on non-burst edge entries (and as pct, not raw) ──
        MOM_CONFIRM_PCT = 0.0005    # 0.05% — small confirmation for edge-only entries
        # ── CHANGE 6: decay exit uses pct momentum and a stricter edge threshold ──
        DECAY_MOM_PCT   = -0.0020   # delayed exit: requires stronger decline (was -0.0008)
        DECAY_EDGE_TH   = 0.002
        # ── CHANGE 7: trailing stop — exit if price retreats X% from peak ──
        TRAILING_STOP   = 0.008     # 0.8% drawdown from peak — give winners more room
        # ── CHANGE 8: cooldown — 3 ticks after clean exit, 7 after rapid flip ──
        COOLDOWN_NORMAL = 3         # was 5 for all cases
        COOLDOWN_FLIP   = 7         # longer cooldown only after a quick reversal

        signal = "HOLD"

        # ── BURST OVERRIDE (highest priority) ──────────────────────────────────
        # NOTE: burst entries are NOT subject to momentum confirmation — burst IS
        # the early-move signal; filtering it with single-tick momentum kills it.
        if burst_pct > BURST_TH:
            signal = "BUY"
        elif burst_pct < -BURST_TH:
            signal = "SELL"
        # ── EDGE-BASED ENTRY (with light momentum confirmation) ─────────────────
        else:
            if edge_avg > EDGE_AVG_TH or (edge > EDGE_SPIKE_TH and edge_avg > 0):
                # Require just a tiny positive tick to avoid buying into a brief spike
                if momentum_pct > -MOM_CONFIRM_PCT:   # not actively falling → ok
                    signal = "BUY"
            elif edge_avg < -EDGE_AVG_TH or (edge < -EDGE_SPIKE_TH and edge_avg < 0):
                if momentum_pct < MOM_CONFIRM_PCT:    # not actively rising → ok
                    signal = "SELL"

        # ── HOLD THROUGH MICRO NOISE ────────────────────────────────────────────
        # Suppress an exit signal while momentum is still positive (pct-based now)
        if has_position and signal == "SELL":
            if momentum_pct > -0.0030:     # hold unless price is clearly dropping hard
                signal = "HOLD"

        # ── EXIT ON MOMENTUM DECAY (pct-based, stricter edge requirement) ───────
        if has_position and signal != "SELL":
            if momentum_pct < DECAY_MOM_PCT and edge_avg < DECAY_EDGE_TH:
                signal = "SELL"

        # ── TRAILING STOP (new — protect profits from large drawdowns) ──────────
        if has_position and signal != "SELL" and self.peak_price is not None:
            drawdown_from_peak = (price - self.peak_price) / self.peak_price
            if drawdown_from_peak < -TRAILING_STOP:
                log.info("⚡ TRAILING STOP triggered (drawdown=%.4f)", drawdown_from_peak)
                signal = "SELL"

        # ── SIGNAL CONSISTENCY FILTER (ANTI-FLIP) ───────────────────────────────
        if signal != "HOLD":
            if signal == self.last_signal:
                self.repeat_count += 1
            else:
                self.repeat_count = 0
                self.last_signal = signal
        else:
            self.repeat_count = 0

        # ── COOLDOWN (adaptive) ─────────────────────────────────────────────────
        # Use a shorter cooldown by default; longer only after a very recent flip
        ticks_since_trade = self.tick - self.last_trade_tick
        ticks_since_entry = self.tick - self.last_entry_tick
        # "rapid flip" = entered and exited within 3 ticks — penalise more
        rapid_flip = (ticks_since_entry <= 3) and (ticks_since_trade <= 3)
        required_cooldown = COOLDOWN_FLIP if rapid_flip else COOLDOWN_NORMAL
        if ticks_since_trade < required_cooldown:
            signal = "HOLD"

        # Only 1 position at a time (unchanged)
        if has_position and signal == "BUY":
            signal = "HOLD"
        if not has_position and signal == "SELL":
            signal = "HOLD"
        
        # ── EXECUTION ────────────────────────────────────────────────────────────
        if signal == "BUY" and cash > 100:
            # Size off CASH (not nw) so the guard below never silently blocks.
            # Use 95% of available cash — leaves a small buffer for fees/rounding.
            qty = math.floor((cash * 0.95) / price)
            if qty > 0:
                log.info("▲ ORDER BUY %d shares at %.2f", qty, price)
                res, st = _api_call("POST", f"{API_BASE}{team_ep}/buy", json={"quantity": int(qty)})
                if st == 200:
                    self.last_trade_tick = self.tick
                    self.last_entry_tick = self.tick
                    self.entry_price = price
                    self.peak_price = price

        elif signal == "SELL" and shares > 0:
            log.info("▼ ORDER SELL %d shares at %.2f", shares, price)
            res, st = _api_call("POST", f"{API_BASE}{team_ep}/sell", json={"quantity": int(shares)})
            if st == 200:
                self.last_trade_tick = self.tick
                self.entry_price = None
                self.peak_price = None
        
        drawdown_str = ""
        if has_position and self.peak_price:
            dd = (price - self.peak_price) / self.peak_price
            drawdown_str = f" | PeakDD:{dd:.4f}"

        log.info("Tick %d | Price: %.4f | Edge:%.4f | AvgEdge:%.4f | MomPct:%.5f | Burst:%.5f | Signal: %s | NW: %.0f%s",
                 self.tick, price, edge, edge_avg, momentum_pct, burst_pct, signal, nw, drawdown_str)

if __name__ == "__main__":
    agent = Agent()
    agent.run()
       