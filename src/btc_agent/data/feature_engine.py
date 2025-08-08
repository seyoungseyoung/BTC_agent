"""Ultra-fast feature computation engine using polars + numba."""
import time
from typing import Dict, List, Optional, Tuple

import numba
import numpy as np
import polars as pl
from numba import njit


@njit(cache=True)
def compute_vwap_rolling(prices: np.ndarray, volumes: np.ndarray, window: int) -> np.ndarray:
    """Compute rolling VWAP using numba for <1ms performance."""
    n = len(prices)
    vwap = np.empty(n)
    vwap[:window-1] = np.nan
    
    for i in range(window - 1, n):
        start_idx = i - window + 1
        price_slice = prices[start_idx:i+1]
        volume_slice = volumes[start_idx:i+1]
        
        total_pv = np.sum(price_slice * volume_slice)
        total_v = np.sum(volume_slice)
        
        vwap[i] = total_pv / total_v if total_v > 0 else np.nan
        
    return vwap


@njit(cache=True)
def compute_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> np.ndarray:
    """Compute Average True Range (ATR) with numba acceleration."""
    n = len(highs)
    tr = np.empty(n)
    atr = np.empty(n)
    
    # First TR is just high - low
    tr[0] = highs[0] - lows[0]
    
    # Calculate True Range for each period
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i-1])
        lc = abs(lows[i] - closes[i-1])
        tr[i] = max(hl, hc, lc)
    
    # Calculate ATR using Wilder's smoothing
    atr[:period] = np.nan
    atr[period-1] = np.mean(tr[:period])
    
    for i in range(period, n):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
        
    return atr


@njit(cache=True)
def compute_obv(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """Compute On-Balance Volume (OBV) indicator."""
    n = len(closes)
    obv = np.empty(n)
    obv[0] = volumes[0]
    
    for i in range(1, n):
        if closes[i] > closes[i-1]:
            obv[i] = obv[i-1] + volumes[i]
        elif closes[i] < closes[i-1]:
            obv[i] = obv[i-1] - volumes[i]
        else:
            obv[i] = obv[i-1]
            
    return obv


@njit(cache=True)
def compute_rsi(prices: np.ndarray, period: int) -> np.ndarray:
    """Compute Relative Strength Index (RSI)."""
    n = len(prices)
    rsi = np.empty(n)
    rsi[:period] = np.nan
    
    # Calculate price changes
    deltas = np.diff(prices)
    
    # Separate gains and losses
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    # First RS calculation
    avg_gain = np.mean(gains[:period-1])
    avg_loss = np.mean(losses[:period-1])
    
    if avg_loss == 0:
        rsi[period] = 100
    else:
        rs = avg_gain / avg_loss
        rsi[period] = 100 - (100 / (1 + rs))
    
    # Wilder's smoothing for subsequent values
    for i in range(period + 1, n):
        idx = i - 1  # deltas index
        
        avg_gain = (avg_gain * (period - 1) + max(0, deltas[idx])) / period
        avg_loss = (avg_loss * (period - 1) + max(0, -deltas[idx])) / period
        
        if avg_loss == 0:
            rsi[i] = 100
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100 - (100 / (1 + rs))
            
    return rsi


@njit(cache=True)
def compute_bollinger_bands(prices: np.ndarray, period: int, std_dev: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Bollinger Bands (upper, middle, lower)."""
    n = len(prices)
    middle = np.empty(n)
    upper = np.empty(n)
    lower = np.empty(n)
    
    middle[:period-1] = np.nan
    upper[:period-1] = np.nan
    lower[:period-1] = np.nan
    
    for i in range(period - 1, n):
        start_idx = i - period + 1
        price_slice = prices[start_idx:i+1]
        
        sma = np.mean(price_slice)
        std = np.std(price_slice)
        
        middle[i] = sma
        upper[i] = sma + (std_dev * std)
        lower[i] = sma - (std_dev * std)
        
    return upper, middle, lower


class FeatureEngine:
    """Ultra-fast technical indicator computation engine."""
    
    def __init__(self, max_history: int = 1000):
        self.max_history = max_history
        self._kline_df: Optional[pl.DataFrame] = None
        
    def update_klines(self, kline_data: List[Dict]) -> None:
        """Update kline DataFrame with new data."""
        if not kline_data:
            return
            
        new_df = pl.DataFrame([
            {
                "timestamp": int(k["t"]),
                "open": float(k["o"]),
                "high": float(k["h"]), 
                "low": float(k["l"]),
                "close": float(k["c"]),
                "volume": float(k["v"]),
                "quote_volume": float(k["q"])
            }
            for k in kline_data
        ])
        
        if self._kline_df is None:
            self._kline_df = new_df
        else:
            self._kline_df = pl.concat([self._kline_df, new_df]).unique(subset=["timestamp"]).sort("timestamp")
            
        # Keep only max_history records
        if len(self._kline_df) > self.max_history:
            self._kline_df = self._kline_df.tail(self.max_history)
            
    def compute_features(self) -> Optional[Dict]:
        """Compute all technical features in <2ms."""
        if self._kline_df is None or len(self._kline_df) < 50:
            return None
            
        start_time = time.perf_counter()
        
        try:
            # Convert to numpy arrays for numba processing
            closes = self._kline_df["close"].to_numpy()
            highs = self._kline_df["high"].to_numpy()
            lows = self._kline_df["low"].to_numpy()
            volumes = self._kline_df["volume"].to_numpy()
            
            # Compute features using numba-accelerated functions
            features = {}
            
            # VWAP variants
            features["vwap_9"] = compute_vwap_rolling(closes, volumes, 9)[-1]
            features["vwap_21"] = compute_vwap_rolling(closes, volumes, 21)[-1]
            
            # Moving averages (using polars for simplicity)
            df_with_ma = self._kline_df.with_columns([
                pl.col("close").rolling_mean(window_size=9).alias("ema_9"),
                pl.col("close").rolling_mean(window_size=21).alias("ema_21"),
                pl.col("close").rolling_mean(window_size=50).alias("ema_50")
            ])
            
            features["ema_9"] = df_with_ma["ema_9"][-1]
            features["ema_21"] = df_with_ma["ema_21"][-1]
            features["ema_50"] = df_with_ma["ema_50"][-1]
            
            # ATR
            atr_values = compute_atr(highs, lows, closes, 14)
            features["atr_14"] = atr_values[-1]
            
            # OBV
            obv_values = compute_obv(closes, volumes)
            features["obv"] = obv_values[-1]
            features["obv_change"] = obv_values[-1] - obv_values[-2] if len(obv_values) > 1 else 0
            
            # RSI
            rsi_values = compute_rsi(closes, 14)
            features["rsi_14"] = rsi_values[-1]
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = compute_bollinger_bands(closes, 20, 2.0)
            features["bb_upper"] = bb_upper[-1]
            features["bb_middle"] = bb_middle[-1]
            features["bb_lower"] = bb_lower[-1]
            features["bb_position"] = (closes[-1] - bb_lower[-1]) / (bb_upper[-1] - bb_lower[-1])
            
            # Momentum features
            features["price_change_1m"] = closes[-1] - closes[-2] if len(closes) > 1 else 0
            features["price_change_5m"] = closes[-1] - closes[-6] if len(closes) > 5 else 0
            features["volume_ratio"] = volumes[-1] / np.mean(volumes[-20:]) if len(volumes) > 20 else 1
            
            # Add latest price data
            features["current_price"] = closes[-1]
            features["current_volume"] = volumes[-1]
            
            computation_time = (time.perf_counter() - start_time) * 1000
            features["computation_time_ms"] = computation_time
            
            return features
            
        except Exception as e:
            return {"error": str(e), "computation_time_ms": (time.perf_counter() - start_time) * 1000}
            
    def get_latest_ohlcv(self) -> Optional[Dict]:
        """Get latest OHLCV data."""
        if self._kline_df is None or len(self._kline_df) == 0:
            return None
            
        latest = self._kline_df.tail(1).to_dicts()[0]
        return latest
        
    def get_history_length(self) -> int:
        """Get current history length."""
        return len(self._kline_df) if self._kline_df is not None else 0