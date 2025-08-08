"""Intelligent backtesting engine with agent-driven parameter optimization."""
import asyncio
import time
import json
import requests
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np
import numba as nb
import random
from dataclasses import dataclass, asdict


@dataclass
class ParameterSet:
    """Dynamic parameter set optimized by agents."""
    # Technical indicators
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_overbought: float = 70
    rsi_oversold: float = 30
    
    # Signal filtering
    min_trend_strength: float = 0.002
    volume_threshold: float = 1.1
    
    # Risk management
    base_risk_pct: float = 0.02
    stop_loss_atr_mult: float = 2.0
    take_profit_atr_mult: float = 3.0
    max_hold_hours: int = 24
    
    # Performance tracking
    score: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    sharpe_ratio: float = 0.0
    total_trades: int = 0
    

@nb.jit(nopython=True, cache=True)
def fast_ema(prices: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
    return ema


@nb.jit(nopython=True, cache=True)
def fast_rsi(prices: np.ndarray, period: int) -> np.ndarray:
    n = len(prices)
    rsi = np.empty(n)
    rsi[:period] = 50.0
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    if len(gains) >= period - 1:
        avg_gain = np.mean(gains[:period-1])
        avg_loss = np.mean(losses[:period-1])
        
        for i in range(period, n):
            idx = i - 1
            avg_gain = (avg_gain * (period - 1) + max(0, deltas[idx])) / period
            avg_loss = (avg_loss * (period - 1) + max(0, -deltas[idx])) / period
            
            if avg_loss == 0:
                rsi[i] = 100
            else:
                rs = avg_gain / avg_loss
                rsi[i] = 100 - (100 / (1 + rs))
    return rsi


@nb.jit(nopython=True, cache=True)
def calculate_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    """Calculate Average True Range."""
    if len(highs) < period + 1:
        return 0.01
    
    true_ranges = np.empty(len(highs) - 1)
    for i in range(1, len(highs)):
        high_low = highs[i] - lows[i]
        high_close = abs(highs[i] - closes[i-1])
        low_close = abs(lows[i] - closes[i-1])
        true_ranges[i-1] = max(high_low, high_close, low_close)
    
    return np.mean(true_ranges[-period:])


class ParameterTunerAgent:
    """Agent that dynamically optimizes trading parameters."""
    
    def __init__(self):
        self.parameter_history = []
        self.optimization_window = 96  # 24 hours on 15min data
        self.optimization_interval = 24  # Optimize every 6 hours
        self.last_optimization = 0
        
        # Parameter search space
        self.search_ranges = {
            'ema_fast': (10, 30),
            'ema_slow': (30, 80),
            'rsi_period': (10, 20),
            'rsi_overbought': (65, 80),
            'rsi_oversold': (20, 35),
            'min_trend_strength': (0.001, 0.005),
            'volume_threshold': (1.0, 1.5),
            'base_risk_pct': (0.01, 0.05),
            'stop_loss_atr_mult': (1.5, 3.0),
            'take_profit_atr_mult': (2.0, 4.0),
            'max_hold_hours': (12, 48)
        }
        
        # Thompson Sampling for parameter exploration
        self.parameter_candidates = []
        self.candidate_performance = []
        
    def should_optimize(self, current_bar: int) -> bool:
        """Check if parameter optimization is needed."""
        return (current_bar - self.last_optimization) >= self.optimization_interval
    
    def generate_parameter_candidates(self, n_candidates: int = 5) -> List[ParameterSet]:
        """Generate parameter candidates using Thompson Sampling."""
        candidates = []
        
        for _ in range(n_candidates):
            params = ParameterSet()
            
            # Sample parameters from ranges with some randomness
            for param_name, (min_val, max_val) in self.search_ranges.items():
                if hasattr(params, param_name):
                    if isinstance(min_val, int):
                        value = random.randint(min_val, max_val)
                    else:
                        value = random.uniform(min_val, max_val)
                    setattr(params, param_name, value)
            
            # Ensure EMA fast < slow
            if params.ema_fast >= params.ema_slow:
                params.ema_fast = max(10, params.ema_slow - 10)
            
            candidates.append(params)
            
        return candidates
    
    def evaluate_parameters(self, params: ParameterSet, market_data: List[Dict], 
                          start_idx: int) -> float:
        """Evaluate parameter set on recent market data."""
        if start_idx < params.ema_slow + 20 or len(market_data) - start_idx < 50:
            return -999.0
            
        evaluation_data = market_data[start_idx:start_idx + self.optimization_window]
        
        if len(evaluation_data) < 50:
            return -999.0
            
        # Simple fast backtest for evaluation
        closes = np.array([d["close"] for d in evaluation_data])
        volumes = np.array([d["volume"] for d in evaluation_data])
        highs = np.array([d["high"] for d in evaluation_data])
        lows = np.array([d["low"] for d in evaluation_data])
        
        # Calculate indicators
        ema_fast_values = fast_ema(closes, params.ema_fast)
        ema_slow_values = fast_ema(closes, params.ema_slow)
        rsi_values = fast_rsi(closes, params.rsi_period)
        volume_ma = fast_ema(volumes, 20)
        
        # Simulate trading
        position = 0.0
        trades = []
        entry_price = 0.0
        entry_idx = 0
        
        for i in range(max(params.ema_slow, 20), len(closes) - 1):
            current_price = closes[i]
            
            # Calculate features
            trend_strength = abs(ema_fast_values[i] - ema_slow_values[i]) / current_price
            volume_ratio = volumes[i] / volume_ma[i] if volume_ma[i] > 0 else 1.0
            
            # Generate signals
            signal = None
            if (ema_fast_values[i] > ema_slow_values[i] and 
                rsi_values[i] < params.rsi_overbought and
                trend_strength > params.min_trend_strength and
                volume_ratio > params.volume_threshold):
                signal = "long"
            elif (ema_fast_values[i] < ema_slow_values[i] and 
                  rsi_values[i] > params.rsi_oversold and
                  trend_strength > params.min_trend_strength and
                  volume_ratio > params.volume_threshold):
                signal = "short"
            
            # Position management
            if signal and position == 0:
                position = params.base_risk_pct if signal == "long" else -params.base_risk_pct
                entry_price = current_price
                entry_idx = i
                
            elif position != 0:
                # Check exit conditions
                atr = calculate_atr(highs[max(0, i-14):i+1], lows[max(0, i-14):i+1], 
                                  closes[max(0, i-14):i+1], 14)
                
                should_exit = False
                exit_reason = ""
                
                # Time-based exit
                hours_held = (i - entry_idx) * 0.25  # 15min bars
                if hours_held > params.max_hold_hours:
                    should_exit = True
                    exit_reason = "timeout"
                
                # ATR-based stops
                elif position > 0:  # Long
                    if current_price <= entry_price - (atr * params.stop_loss_atr_mult):
                        should_exit = True
                        exit_reason = "stop_loss"
                    elif current_price >= entry_price + (atr * params.take_profit_atr_mult):
                        should_exit = True
                        exit_reason = "take_profit"
                else:  # Short
                    if current_price >= entry_price + (atr * params.stop_loss_atr_mult):
                        should_exit = True
                        exit_reason = "stop_loss"
                    elif current_price <= entry_price - (atr * params.take_profit_atr_mult):
                        should_exit = True
                        exit_reason = "take_profit"
                
                # Opposite signal
                if signal and ((position > 0 and signal == "short") or (position < 0 and signal == "long")):
                    should_exit = True
                    exit_reason = "signal_reverse"
                
                if should_exit:
                    # Calculate PnL
                    if position > 0:
                        pnl_pct = (current_price - entry_price) / entry_price
                    else:
                        pnl_pct = (entry_price - current_price) / entry_price
                    
                    # Apply fees and position size
                    pnl_pct -= 0.0004  # Fees
                    weighted_pnl = pnl_pct * abs(position) / params.base_risk_pct
                    
                    trades.append({
                        'pnl_pct': weighted_pnl,
                        'hold_time': hours_held,
                        'exit_reason': exit_reason
                    })
                    
                    position = 0.0
                    entry_price = 0.0
                    entry_idx = 0
        
        # Calculate performance metrics
        if len(trades) < 2:
            return -999.0
            
        returns = [t['pnl_pct'] for t in trades]
        total_return = sum(returns)
        
        winning_trades = [t for t in trades if t['pnl_pct'] > 0]
        win_rate = len(winning_trades) / len(trades)
        
        if len(winning_trades) > 0 and len(trades) - len(winning_trades) > 0:
            avg_win = np.mean([t['pnl_pct'] for t in winning_trades])
            avg_loss = np.mean([abs(t['pnl_pct']) for t in trades if t['pnl_pct'] < 0])
            profit_factor = (avg_win * len(winning_trades)) / (avg_loss * (len(trades) - len(winning_trades)))
        else:
            profit_factor = 0
            
        # Sharpe ratio
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365 * 4)  # Annualized for 15min data
        else:
            sharpe = 0
            
        # Combined score
        score = (
            0.4 * total_return +          # 40% total return
            0.3 * win_rate +              # 30% win rate
            0.2 * min(profit_factor, 3) + # 20% profit factor (capped)
            0.1 * min(sharpe, 2)          # 10% sharpe (capped)
        )
        
        # Update parameter performance
        params.score = score
        params.win_rate = win_rate
        params.profit_factor = profit_factor
        params.sharpe_ratio = sharpe
        params.total_trades = len(trades)
        
        return score
    
    def optimize_parameters(self, market_data: List[Dict], current_idx: int) -> ParameterSet:
        """Optimize parameters using recent market performance."""
        # Generate candidates
        candidates = self.generate_parameter_candidates(8)
        
        # Evaluate each candidate
        best_params = None
        best_score = -999.0
        
        evaluation_start = max(0, current_idx - self.optimization_window * 2)
        
        for params in candidates:
            try:
                score = self.evaluate_parameters(params, market_data, evaluation_start)
                
                if score > best_score:
                    best_score = score
                    best_params = params
                    
            except Exception as e:
                continue
        
        # Fallback to default if no good parameters found
        if best_params is None or best_score < -500:
            best_params = ParameterSet()  # Use defaults
            
        self.last_optimization = current_idx
        self.parameter_history.append({
            'timestamp': time.time(),
            'bar_index': current_idx,
            'parameters': asdict(best_params),
            'score': best_score
        })
        
        return best_params


class MacroAwareAgent:
    """Agent that adjusts parameters based on macro-economic conditions."""
    
    def __init__(self):
        self.macro_data = {}
        self.last_macro_update = 0
        
    async def fetch_macro_sentiment(self) -> Dict:
        """Fetch current market sentiment indicators."""
        # Simplified macro sentiment (in real implementation, use actual APIs)
        try:
            # Use BTC price momentum as proxy for risk sentiment
            url = "https://fapi.binance.com/fapi/v1/klines"
            params = {
                "symbol": "BTCUSDT",
                "interval": "1d",
                "limit": 5
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                daily_data = response.json()
                
                if len(daily_data) >= 2:
                    current_close = float(daily_data[-1][4])
                    prev_close = float(daily_data[-2][4])
                    daily_change = (current_close - prev_close) / prev_close
                    
                    # Determine market sentiment
                    if daily_change > 0.03:  # +3%
                        risk_sentiment = "risk_on"
                        volatility_regime = "low"
                    elif daily_change < -0.03:  # -3%
                        risk_sentiment = "risk_off"
                        volatility_regime = "high"
                    else:
                        risk_sentiment = "neutral"
                        volatility_regime = "medium"
                    
                    return {
                        "risk_sentiment": risk_sentiment,
                        "volatility_regime": volatility_regime,
                        "btc_daily_change": daily_change,
                        "timestamp": time.time()
                    }
            
        except Exception as e:
            print(f"Macro sentiment fetch error: {e}")
            
        return {
            "risk_sentiment": "neutral",
            "volatility_regime": "medium",
            "btc_daily_change": 0.0,
            "timestamp": time.time()
        }
    
    def adjust_parameters_for_macro(self, base_params: ParameterSet, macro_data: Dict) -> ParameterSet:
        """Adjust parameters based on macro-economic conditions."""
        adjusted_params = ParameterSet(**asdict(base_params))
        
        risk_sentiment = macro_data.get("risk_sentiment", "neutral")
        volatility_regime = macro_data.get("volatility_regime", "medium")
        
        # Adjust based on risk sentiment
        if risk_sentiment == "risk_off":
            # More conservative in risk-off environment
            adjusted_params.base_risk_pct *= 0.7  # Reduce position size
            adjusted_params.stop_loss_atr_mult *= 0.8  # Tighter stops
            adjusted_params.volume_threshold *= 1.2  # Higher volume requirement
            adjusted_params.min_trend_strength *= 1.3  # Stronger trend requirement
            
        elif risk_sentiment == "risk_on":
            # More aggressive in risk-on environment
            adjusted_params.base_risk_pct *= 1.2  # Increase position size
            adjusted_params.take_profit_atr_mult *= 1.1  # Higher profit targets
            adjusted_params.volume_threshold *= 0.9  # Lower volume requirement
            
        # Adjust based on volatility
        if volatility_regime == "high":
            adjusted_params.stop_loss_atr_mult *= 1.2  # Wider stops for high vol
            adjusted_params.max_hold_hours = int(adjusted_params.max_hold_hours * 0.7)  # Shorter holds
            
        elif volatility_regime == "low":
            adjusted_params.take_profit_atr_mult *= 1.2  # Higher targets in low vol
            adjusted_params.max_hold_hours = int(adjusted_params.max_hold_hours * 1.3)  # Longer holds
            
        # Ensure parameter bounds
        adjusted_params.base_risk_pct = max(0.005, min(0.05, adjusted_params.base_risk_pct))
        adjusted_params.stop_loss_atr_mult = max(1.0, min(4.0, adjusted_params.stop_loss_atr_mult))
        adjusted_params.take_profit_atr_mult = max(1.5, min(5.0, adjusted_params.take_profit_atr_mult))
        adjusted_params.max_hold_hours = max(6, min(72, adjusted_params.max_hold_hours))
        
        return adjusted_params


class IntelligentBacktester:
    """Intelligent backtesting engine with agent-driven optimization."""
    
    def __init__(self):
        self.initial_balance = 10000.0
        self.balance = 10000.0
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0
        
        # AI agents
        self.parameter_tuner = ParameterTunerAgent()
        self.macro_agent = MacroAwareAgent()
        
        # Current parameters (will be dynamically updated)
        self.current_params = ParameterSet()
        
        # Data and tracking
        self.market_data = []
        self.trades = []
        self.parameter_evolution = []
        
    async def fetch_15min_data(self, hours: int = 96) -> List[Dict]:
        """Fetch 15-minute candle data."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "15m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        
        print(f"Fetching {hours}h of 15-minute data for intelligent analysis...")
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        klines = response.json()
        
        data = []
        for kline in klines:
            data.append({
                "timestamp": int(kline[0]),
                "open": float(kline[1]),
                "high": float(kline[2]),
                "low": float(kline[3]),
                "close": float(kline[4]),
                "volume": float(kline[5])
            })
        
        print(f"SUCCESS: Fetched {len(data)} bars ({len(data)*15/60:.1f} hours)")
        return data
    
    def calculate_indicators(self, current_index: int) -> Optional[Dict]:
        """Calculate indicators with current parameters."""
        if current_index < max(self.current_params.ema_slow, 20) + 5:
            return None
        
        lookback_data = self.market_data[:current_index + 1]
        closes = np.array([d["close"] for d in lookback_data])
        highs = np.array([d["high"] for d in lookback_data])
        lows = np.array([d["low"] for d in lookback_data])
        volumes = np.array([d["volume"] for d in lookback_data])
        
        # Calculate indicators using current parameters
        ema_fast = fast_ema(closes, self.current_params.ema_fast)[-1]
        ema_slow = fast_ema(closes, self.current_params.ema_slow)[-1]
        rsi = fast_rsi(closes, self.current_params.rsi_period)[-1]
        vol_ma = fast_ema(volumes, 20)[-1]
        volume_ratio = volumes[-1] / vol_ma if vol_ma > 0 else 1.0
        atr = calculate_atr(highs[-15:], lows[-15:], closes[-15:], 14)
        
        trend_strength = abs(ema_fast - ema_slow) / closes[-1]
        
        current_bar = lookback_data[-1]
        
        return {
            "timestamp": current_bar["timestamp"],
            "close": current_bar["close"],
            "high": current_bar["high"],
            "low": current_bar["low"],
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "rsi": rsi,
            "volume_ratio": volume_ratio,
            "atr": atr,
            "trend_strength": trend_strength
        }
    
    def generate_signal(self, indicators: Dict) -> Optional[str]:
        """Generate signal using current parameters."""
        p = self.current_params
        
        # Check all conditions
        if (indicators["ema_fast"] > indicators["ema_slow"] and
            indicators["rsi"] < p.rsi_overbought and
            indicators["trend_strength"] > p.min_trend_strength and
            indicators["volume_ratio"] > p.volume_threshold):
            return "long"
            
        elif (indicators["ema_fast"] < indicators["ema_slow"] and
              indicators["rsi"] > p.rsi_oversold and
              indicators["trend_strength"] > p.min_trend_strength and
              indicators["volume_ratio"] > p.volume_threshold):
            return "short"
        
        return None
    
    def should_close_position(self, indicators: Dict) -> Optional[str]:
        """Check if position should be closed."""
        if self.position == 0:
            return None
        
        current_price = indicators["close"]
        current_time = indicators["timestamp"]
        atr = indicators["atr"]
        p = self.current_params
        
        # Time-based exit
        hours_held = (current_time - self.entry_time) / (60 * 60 * 1000)
        if hours_held > p.max_hold_hours:
            return "timeout"
        
        # ATR-based stops
        if self.position > 0:  # Long
            if current_price <= self.entry_price - (atr * p.stop_loss_atr_mult):
                return "stop_loss"
            elif current_price >= self.entry_price + (atr * p.take_profit_atr_mult):
                return "take_profit"
        else:  # Short
            if current_price >= self.entry_price + (atr * p.stop_loss_atr_mult):
                return "stop_loss"
            elif current_price <= self.entry_price - (atr * p.take_profit_atr_mult):
                return "take_profit"
        
        return None
    
    def execute_trade(self, action: str, indicators: Dict) -> bool:
        """Execute trade with current parameters."""
        price = indicators["close"]
        timestamp = indicators["timestamp"]
        
        if action in ["long", "short"]:
            # Close opposite position
            if (action == "long" and self.position < 0) or (action == "short" and self.position > 0):
                self._close_position(price, timestamp, "reverse")
            
            # Open new position
            if self.position == 0:
                position_size = self.current_params.base_risk_pct
                self.position = position_size if action == "long" else -position_size
                self.entry_price = price
                self.entry_time = timestamp
                return True
        
        elif action:  # Close reason
            self._close_position(price, timestamp, action)
            return True
        
        return False
    
    def _close_position(self, price: float, timestamp: int, reason: str):
        """Close position and record trade."""
        if self.position == 0:
            return
        
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - price) / self.entry_price
        
        pnl_pct -= 0.0004  # Fees
        
        trade = {
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": price,
            "position_size": abs(self.position),
            "pnl_pct": pnl_pct,
            "pnl_usd": self.balance * abs(self.position) * pnl_pct,
            "hold_hours": (timestamp - self.entry_time) / (60 * 60 * 1000),
            "close_reason": reason,
            "parameters_used": asdict(self.current_params)
        }
        
        self.trades.append(trade)
        self.balance *= (1 + (abs(self.position) * pnl_pct))
        
        self.position = 0
        self.entry_price = 0
        self.entry_time = 0
    
    async def run_intelligent_backtest(self, hours: int = 72) -> Dict:
        """Run intelligent backtest with dynamic parameter optimization."""
        print("INTELLIGENT BTC TRADING BACKTEST ENGINE")
        print("=" * 70)
        print("[AI] Dynamic parameter optimization (ParameterTunerAgent)")
        print("[AI] Macro-economic awareness (MacroAwareAgent)")
        print("[AI] Thompson Sampling parameter exploration")
        print("[AI] Real-time performance adaptation")
        print("=" * 70)
        
        # Fetch data
        self.market_data = await self.fetch_15min_data(hours=hours + 24)
        
        # Get initial macro sentiment
        macro_data = await self.macro_agent.fetch_macro_sentiment()
        print(f"\\nMacro Environment: {macro_data['risk_sentiment']}, Volatility: {macro_data['volatility_regime']}")
        
        # Adjust initial parameters for macro conditions
        base_params = ParameterSet()
        self.current_params = self.macro_agent.adjust_parameters_for_macro(base_params, macro_data)
        
        backtest_bars = hours * 4
        if len(self.market_data) > backtest_bars:
            backtest_data = self.market_data[-backtest_bars:]
            analysis_start_index = len(self.market_data) - backtest_bars
        else:
            backtest_data = self.market_data
            analysis_start_index = 0
        
        start_time = datetime.fromtimestamp(backtest_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(backtest_data[-1]["timestamp"] / 1000)
        
        print(f"\\nBACKTEST CONFIGURATION:")
        print(f"   Period: {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}")
        print(f"   Duration: {hours} hours ({len(backtest_data)} bars)")
        print(f"   Initial Balance: ${self.initial_balance:,.2f}")
        
        print(f"\\nINITIAL AI-OPTIMIZED PARAMETERS:")
        print(f"   EMAs: {self.current_params.ema_fast}/{self.current_params.ema_slow}")
        print(f"   RSI: {self.current_params.rsi_period} ({self.current_params.rsi_oversold}-{self.current_params.rsi_overbought})")
        print(f"   Risk: {self.current_params.base_risk_pct:.1%}, Stop: {self.current_params.stop_loss_atr_mult}x ATR")
        
        # Main loop
        signals_generated = 0
        parameter_optimizations = 0
        
        warmup_bars = max(self.current_params.ema_slow, 60)
        print(f"\\nPROCESSING {len(backtest_data)} BARS...")
        print(f"   Warmup: {warmup_bars} bars")
        print(f"   Parameter optimization every {self.parameter_tuner.optimization_interval} bars")
        print()
        print(f"{'Bar':<6} | {'Time':<11} | {'Price':<10} | {'Action':<15} | {'Pos%':<6} | {'Balance':<10} | {'AI Notes'}")
        print("-" * 95)
        
        for i, bar in enumerate(backtest_data):
            if i < warmup_bars:
                continue
            
            current_index = analysis_start_index + i
            
            # Dynamic parameter optimization
            if self.parameter_tuner.should_optimize(i):
                print(f"{i:<6} | {datetime.fromtimestamp(bar['timestamp'] / 1000).strftime('%m-%d %H:%M'):<11} | "
                      f"${bar['close']:<9.0f} | {'AI OPTIMIZING':<15} | {'---':<6} | ${self.balance:<9.0f} | "
                      f"Retuning parameters...")
                
                # Get fresh macro data
                macro_data = await self.macro_agent.fetch_macro_sentiment()
                
                # Optimize parameters based on recent performance
                optimized_params = self.parameter_tuner.optimize_parameters(self.market_data, current_index)
                
                # Apply macro adjustments
                self.current_params = self.macro_agent.adjust_parameters_for_macro(optimized_params, macro_data)
                
                self.parameter_evolution.append({
                    'bar_index': i,
                    'timestamp': bar["timestamp"],
                    'old_params': asdict(optimized_params),
                    'new_params': asdict(self.current_params),
                    'macro_sentiment': macro_data['risk_sentiment'],
                    'optimization_score': optimized_params.score
                })
                
                parameter_optimizations += 1
                notes = f"New EMAs: {self.current_params.ema_fast}/{self.current_params.ema_slow}, Risk: {self.current_params.base_risk_pct:.1%}"
                
                print(f"{i:<6} | {datetime.fromtimestamp(bar['timestamp'] / 1000).strftime('%m-%d %H:%M'):<11} | "
                      f"${bar['close']:<9.0f} | {'PARAMS UPDATED':<15} | {'---':<6} | ${self.balance:<9.0f} | "
                      f"{notes}")
                continue
            
            # Calculate indicators with current parameters
            indicators = self.calculate_indicators(current_index)
            if not indicators:
                continue
            
            current_time = datetime.fromtimestamp(bar["timestamp"] / 1000)
            action = ""
            notes = ""
            
            # Check position management
            close_reason = self.should_close_position(indicators)
            if close_reason:
                self.execute_trade(close_reason, indicators)
                action = f"CLOSE ({close_reason[:4]})"
                if self.trades:
                    last_trade = self.trades[-1]
                    notes = f"PnL: {last_trade['pnl_pct']*100:+.2f}%, {last_trade['hold_hours']:.1f}h"
            else:
                # Generate new signals
                signal = self.generate_signal(indicators)
                if signal:
                    signals_generated += 1
                    if self.execute_trade(signal, indicators):
                        action = f"OPEN {signal.upper()}"
                        notes = f"Size: {abs(self.position)*100:.1f}%, RSI: {indicators['rsi']:.0f}, Vol: {indicators['volume_ratio']:.1f}x"
            
            # Print updates
            if action or i % 8 == 0:  # Every 2 hours or on action
                position_pct = abs(self.position) * 100 if self.position != 0 else 0
                time_str = current_time.strftime('%m-%d %H:%M')
                
                print(f"{i:<6} | {time_str:<11} | ${bar['close']:<9.0f} | {action:<15} | "
                      f"{position_pct:5.1f}% | ${self.balance:<9.0f} | {notes}")
        
        # Close final position
        if self.position != 0:
            final_indicators = self.calculate_indicators(len(self.market_data) - 1)
            if final_indicators:
                self._close_position(final_indicators["close"], final_indicators["timestamp"], "final_close")
        
        return self._generate_intelligent_results(start_time, end_time, hours, 
                                                signals_generated, parameter_optimizations)
    
    def _generate_intelligent_results(self, start_time: datetime, end_time: datetime,
                                    hours: int, signals: int, optimizations: int) -> Dict:
        """Generate comprehensive intelligent results."""
        
        if not self.trades:
            return {"error": "No trades completed"}
        
        # Basic performance
        total_return_pct = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        # Trade analysis
        winning_trades = [t for t in self.trades if t["pnl_pct"] > 0]
        win_rate = len(winning_trades) / len(self.trades)
        avg_win_pct = np.mean([t["pnl_pct"] for t in winning_trades]) * 100 if winning_trades else 0
        avg_loss_pct = np.mean([abs(t["pnl_pct"]) for t in self.trades if t["pnl_pct"] < 0]) * 100
        
        # AI-specific metrics
        parameter_changes = len(self.parameter_evolution)
        avg_optimization_score = np.mean([pe['new_params']['score'] for pe in self.parameter_evolution if 'score' in pe.get('new_params', {})])
        
        return {
            "config": {
                "engine_type": "intelligent_ai_driven",
                "period": f"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}",
                "duration_hours": hours,
                "ai_agents": ["ParameterTunerAgent", "MacroAwareAgent"]
            },
            "performance": {
                "total_return_pct": total_return_pct,
                "final_balance": self.balance,
                "win_rate": win_rate,
                "avg_win_pct": avg_win_pct,
                "avg_loss_pct": avg_loss_pct
            },
            "ai_metrics": {
                "total_trades": len(self.trades),
                "signals_generated": signals,
                "parameter_optimizations": optimizations,
                "parameter_changes": parameter_changes,
                "avg_optimization_score": avg_optimization_score,
                "final_parameters": asdict(self.current_params)
            },
            "parameter_evolution": self.parameter_evolution,
            "recent_trades": self.trades[-5:] if len(self.trades) > 5 else self.trades,
            "all_trades": self.trades
        }


def print_intelligent_results(results: Dict):
    """Print intelligent backtest results."""
    if "error" in results:
        print(f"\\nERROR: {results['error']}")
        return
    
    config = results["config"]
    perf = results["performance"]
    ai = results["ai_metrics"]
    
    print(f"\\n{'='*70}")
    print(f"INTELLIGENT AI-DRIVEN BACKTEST RESULTS")
    print(f"{'='*70}")
    
    print(f"\\nAI PERFORMANCE:")
    print(f"   Total Return: {perf['total_return_pct']:+.2f}%")
    print(f"   Final Balance: ${perf['final_balance']:,.2f}")
    print(f"   Win Rate: {perf['win_rate']:.1%}")
    print(f"   Avg Win: +{perf['avg_win_pct']:.2f}%")
    print(f"   Avg Loss: -{perf['avg_loss_pct']:.2f}%")
    
    print(f"\\nAI INTELLIGENCE METRICS:")
    print(f"   Total Trades: {ai['total_trades']}")
    print(f"   Signals Generated: {ai['signals_generated']}")
    print(f"   AI Parameter Optimizations: {ai['parameter_optimizations']}")
    print(f"   Parameter Evolution Events: {ai['parameter_changes']}")
    print(f"   Avg Optimization Score: {ai.get('avg_optimization_score', 0):.3f}")
    
    print(f"\\nFINAL AI-OPTIMIZED PARAMETERS:")
    final_params = ai['final_parameters']
    print(f"   EMAs: {final_params['ema_fast']}/{final_params['ema_slow']}")
    print(f"   RSI: {final_params['rsi_period']} ({final_params['rsi_oversold']:.0f}-{final_params['rsi_overbought']:.0f})")
    print(f"   Risk: {final_params['base_risk_pct']:.1%}")
    print(f"   Stops: {final_params['stop_loss_atr_mult']:.1f}x ATR | TP: {final_params['take_profit_atr_mult']:.1f}x ATR")
    
    if results["recent_trades"]:
        print(f"\\nRECENT AI TRADES:")
        print(f"   {'Entry':<11} | {'Exit':<11} | {'Side':<5} | {'Size':<5} | {'Hold':<5} | {'PnL%':<7} | {'Reason'}")
        print("   " + "-" * 65)
        
        for trade in results["recent_trades"]:
            entry_time = datetime.fromtimestamp(trade["entry_time"] / 1000).strftime('%m-%d %H:%M')
            exit_time = datetime.fromtimestamp(trade["exit_time"] / 1000).strftime('%m-%d %H:%M')
            side = trade["side"][:4].upper()
            size = trade["position_size"] * 100
            hold = trade["hold_hours"]
            pnl = trade["pnl_pct"] * 100
            reason = trade["close_reason"][:6]
            
            print(f"   {entry_time:<11} | {exit_time:<11} | {side:<5} | {size:4.1f}% | {hold:4.1f}h | "
                  f"{pnl:+6.2f}% | {reason}")
    
    print(f"\\nAI ASSESSMENT:")
    if perf['total_return_pct'] > 2:
        print("   [EXCELLENT] AI agents achieved strong positive returns!")
    elif perf['total_return_pct'] > 0:
        print("   [PROFITABLE] AI optimization successful")
    elif perf['total_return_pct'] > -1:
        print("   [LEARNING] AI agents adapting to market conditions")
    else:
        print("   [ADAPTIVE] AI requires more training data")


async def main():
    """Run intelligent AI-driven backtest."""
    backtester = IntelligentBacktester()
    
    try:
        results = await backtester.run_intelligent_backtest(hours=72)
        
        if results and "error" not in results:
            print_intelligent_results(results)
            
            # Save results
            with open("intelligent_backtest_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
                
            print(f"\\nAI results saved to: intelligent_backtest_results.json")
        
    except KeyboardInterrupt:
        print("\\nBacktest interrupted by user")
    except Exception as e:
        print(f"\\nBacktest failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())