"""Standalone technical indicators module."""

import numpy as np
from numba import njit


@njit
def fast_ema_nb(prices: np.ndarray, period: int) -> np.ndarray:
    """
    Fast EMA calculation using Numba JIT compilation.
    
    Args:
        prices: Price array
        period: EMA period
        
    Returns:
        EMA values array
    """
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
        
    return ema


@njit
def fast_rsi_nb(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Fast RSI calculation using Numba JIT compilation.
    
    Args:
        prices: Price array
        period: RSI period (default 14)
        
    Returns:
        RSI values array
    """
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    
    # Calculate initial averages
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    
    rsi = np.empty(len(prices))
    rsi[:period] = 50.0  # Default RSI for insufficient data
    
    # Calculate RSI for each point
    for i in range(period, len(prices)):
        idx = i - period
        
        # Update running averages (Wilder's smoothing)
        avg_gain = (avg_gain * (period - 1) + gains[i-1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i-1]) / period
        
        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
            
    return rsi


@njit
def fast_atr_nb(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    """
    Fast ATR (Average True Range) calculation using Numba JIT compilation.
    
    Args:
        highs: High prices array
        lows: Low prices array  
        closes: Close prices array
        period: ATR period (default 14)
        
    Returns:
        ATR values array
    """
    true_ranges = np.empty(len(closes))
    
    # First true range is just high - low
    true_ranges[0] = highs[0] - lows[0]
    
    # Calculate true range for each period
    for i in range(1, len(closes)):
        tr1 = highs[i] - lows[i]
        tr2 = abs(highs[i] - closes[i-1])
        tr3 = abs(lows[i] - closes[i-1])
        true_ranges[i] = max(tr1, tr2, tr3)
    
    # Calculate ATR using Wilder's smoothing
    atr = np.empty_like(true_ranges)
    atr[:period] = np.mean(true_ranges[:period])
    
    for i in range(period, len(true_ranges)):
        atr[i] = (atr[i-1] * (period - 1) + true_ranges[i]) / period
        
    return atr


@njit
def fast_macd_nb(prices: np.ndarray, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> tuple:
    """
    Fast MACD calculation using Numba JIT compilation.
    
    Args:
        prices: Price array
        fast_period: Fast EMA period (default 12)
        slow_period: Slow EMA period (default 26)
        signal_period: Signal line EMA period (default 9)
        
    Returns:
        Tuple of (macd_line, signal_line, histogram)
    """
    fast_ema = fast_ema_nb(prices, fast_period)
    slow_ema = fast_ema_nb(prices, slow_period)
    
    macd_line = fast_ema - slow_ema
    signal_line = fast_ema_nb(macd_line, signal_period)
    histogram = macd_line - signal_line
    
    return macd_line, signal_line, histogram


@njit  
def fast_bollinger_bands_nb(prices: np.ndarray, period: int = 20, std_mult: float = 2.0) -> tuple:
    """
    Fast Bollinger Bands calculation using Numba JIT compilation.
    
    Args:
        prices: Price array
        period: Moving average period (default 20)
        std_mult: Standard deviation multiplier (default 2.0)
        
    Returns:
        Tuple of (upper_band, middle_band, lower_band)
    """
    middle_band = np.empty_like(prices)
    upper_band = np.empty_like(prices)
    lower_band = np.empty_like(prices)
    
    for i in range(len(prices)):
        if i < period - 1:
            # Use available data for initial periods
            window = prices[:i+1]
        else:
            window = prices[i-period+1:i+1]
            
        mean_val = np.mean(window)
        std_val = np.std(window)
        
        middle_band[i] = mean_val
        upper_band[i] = mean_val + (std_mult * std_val)
        lower_band[i] = mean_val - (std_mult * std_val)
        
    return upper_band, middle_band, lower_band


def calculate_all_indicators(prices: np.ndarray, highs: np.ndarray = None, lows: np.ndarray = None) -> dict:
    """
    Calculate all technical indicators for a price series.
    
    Args:
        prices: Close prices array
        highs: High prices array (optional)
        lows: Low prices array (optional)
        
    Returns:
        Dictionary containing all calculated indicators
    """
    if highs is None:
        highs = prices
    if lows is None:
        lows = prices
        
    indicators = {}
    
    # Trend indicators
    indicators['ema_9'] = fast_ema_nb(prices, 9)
    indicators['ema_21'] = fast_ema_nb(prices, 21) 
    indicators['ema_50'] = fast_ema_nb(prices, 50)
    indicators['ema_200'] = fast_ema_nb(prices, 200)
    
    # Momentum indicators
    indicators['rsi'] = fast_rsi_nb(prices, 14)
    macd, signal, histogram = fast_macd_nb(prices)
    indicators['macd'] = macd
    indicators['macd_signal'] = signal
    indicators['macd_histogram'] = histogram
    
    # Volatility indicators
    indicators['atr'] = fast_atr_nb(highs, lows, prices, 14)
    upper_bb, middle_bb, lower_bb = fast_bollinger_bands_nb(prices)
    indicators['bb_upper'] = upper_bb
    indicators['bb_middle'] = middle_bb
    indicators['bb_lower'] = lower_bb
    
    return indicators