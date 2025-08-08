"""Comprehensive backtesting engine with realistic market simulation."""
import asyncio
import time
import json
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import numba as nb
from dataclasses import dataclass


@nb.jit(nopython=True, cache=True)
def fast_ema(prices: np.ndarray, period: int) -> np.ndarray:
    """Calculate EMA using numba."""
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
    
    return ema


@nb.jit(nopython=True, cache=True)
def fast_rsi(prices: np.ndarray, period: int) -> np.ndarray:
    """Calculate RSI using numba."""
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
def optimize_parameters_numba(
    closes: np.ndarray, 
    volumes: np.ndarray,
    ema_short_range: Tuple[int, int],
    ema_long_range: Tuple[int, int],
    rsi_period_range: Tuple[int, int],
    rsi_oversold_range: Tuple[float, float],
    rsi_overbought_range: Tuple[float, float],
    volume_threshold_range: Tuple[float, float],
    n_trials: int = 20
) -> Tuple[int, int, int, float, float, float, float]:
    """Fast parameter optimization using numba."""
    
    best_score = -999.0
    best_params = (9, 21, 14, 30.0, 70.0, 1.2, 0.0)
    
    # Random search for speed
    np.random.seed(42)
    
    for trial in range(n_trials):
        # Random parameter selection
        ema_short = np.random.randint(ema_short_range[0], ema_short_range[1] + 1)
        ema_long = np.random.randint(ema_long_range[0], ema_long_range[1] + 1)
        rsi_period = np.random.randint(rsi_period_range[0], rsi_period_range[1] + 1)
        rsi_oversold = np.random.uniform(rsi_oversold_range[0], rsi_oversold_range[1])
        rsi_overbought = np.random.uniform(rsi_overbought_range[0], rsi_overbought_range[1])
        volume_threshold = np.random.uniform(volume_threshold_range[0], volume_threshold_range[1])
        
        # Ensure valid parameter combinations
        if ema_short >= ema_long:
            continue
            
        # Backtest with these parameters
        pnl, max_dd, sharpe, trades = backtest_strategy_numba(
            closes, volumes, ema_short, ema_long, rsi_period,
            rsi_oversold, rsi_overbought, volume_threshold
        )
        
        if trades < 3:  # Need minimum trades
            continue
            
        # Score function: 60% PnL + 40% Sharpe - 20% MaxDD
        score = 0.6 * pnl + 0.4 * sharpe - 0.2 * max_dd
        
        if score > best_score:
            best_score = score
            best_params = (ema_short, ema_long, rsi_period, rsi_oversold, rsi_overbought, volume_threshold, score)
    
    return best_params


@nb.jit(nopython=True, cache=True)
def backtest_strategy_numba(
    closes: np.ndarray,
    volumes: np.ndarray,
    ema_short: int,
    ema_long: int,
    rsi_period: int,
    rsi_oversold: float,
    rsi_overbought: float,
    volume_threshold: float
) -> Tuple[float, float, float, int]:
    """Ultra-fast backtesting with numba."""
    
    n = len(closes)
    if n < max(ema_long, rsi_period) + 10:
        return 0.0, 0.0, 0.0, 0
    
    # Calculate indicators
    ema_short_values = fast_ema(closes, ema_short)
    ema_long_values = fast_ema(closes, ema_long)
    rsi_values = fast_rsi(closes, rsi_period)
    
    # Volume filter
    vol_ma = fast_ema(volumes, 20)
    vol_ratios = volumes / vol_ma
    
    # Trading simulation
    position = 0.0  # 0=flat, 1=long, -1=short
    trades = []
    entry_price = 0.0
    
    maker_fee = 0.0002  # 0.02%
    taker_fee = 0.0004  # 0.04%
    
    for i in range(max(ema_long, rsi_period) + 5, n - 1):
        current_price = closes[i]
        vol_ratio = vol_ratios[i] if vol_ratios[i] > 0 else 1.0
        
        signal = 0
        
        # EMA crossover signals
        if (ema_short_values[i] > ema_long_values[i] and 
            ema_short_values[i-1] <= ema_long_values[i-1] and
            rsi_values[i] < 70 and vol_ratio > volume_threshold):
            signal = 1  # Long
            
        elif (ema_short_values[i] < ema_long_values[i] and 
              ema_short_values[i-1] >= ema_long_values[i-1] and
              rsi_values[i] > 30 and vol_ratio > volume_threshold):
            signal = -1  # Short
            
        # RSI signals
        elif rsi_values[i] < rsi_oversold and vol_ratio > volume_threshold:
            if position <= 0:
                signal = 1  # Long
                
        elif rsi_values[i] > rsi_overbought and vol_ratio > volume_threshold:
            if position >= 0:
                signal = -1  # Short
        
        # Position management
        if signal != 0 and position == 0:
            # Enter new position
            position = signal
            entry_price = current_price
            
        elif position != 0 and signal == -position:
            # Close position
            exit_price = current_price
            
            if position == 1:  # Close long
                pnl_pct = (exit_price - entry_price) / entry_price
            else:  # Close short
                pnl_pct = (entry_price - exit_price) / entry_price
                
            # Apply fees
            pnl_pct -= (maker_fee + taker_fee)
            trades.append(pnl_pct)
            
            position = 0.0
            entry_price = 0.0
    
    # Calculate metrics
    if len(trades) == 0:
        return 0.0, 0.0, 0.0, 0
        
    total_pnl = sum(trades)
    
    # Calculate max drawdown
    cumulative = np.cumsum(np.array(trades))
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = running_max - cumulative
    max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
    
    # Calculate Sharpe ratio
    if len(trades) > 1:
        std_return = np.std(np.array(trades))
        if std_return > 0:
            sharpe = np.mean(np.array(trades)) / std_return * np.sqrt(365 * 24 * 60)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0
        
    return total_pnl, max_drawdown, sharpe, len(trades)


@dataclass
class BacktestResult:
    """Backtest result container."""
    symbol: str
    start_time: str
    end_time: str
    duration_hours: float
    total_bars: int
    
    # Performance metrics
    total_pnl_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    
    # Trade statistics
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win_pct: float
    avg_loss_pct: float
    
    # Parameter evolution
    parameter_changes: int
    avg_optimization_time_ms: float
    
    # Detailed trades
    trades: List[Dict]
    parameter_history: List[Dict]


class RealisticBacktester:
    """Realistic backtesting engine with no future data leakage."""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        
        # Historical data storage
        self.market_data = []
        self.optimization_window = 720  # 12 hours
        self.optimization_interval = 60  # 60 minutes
        
        # Current parameters
        self.current_params = {
            "ema_short": 9,
            "ema_long": 21,
            "rsi_period": 14,
            "rsi_oversold": 30.0,
            "rsi_overbought": 70.0,
            "volume_threshold": 1.2
        }
        
        # Tracking
        self.trades = []
        self.parameter_history = []
        self.optimization_times = []
        self.last_optimization = 0
        
    async def fetch_historical_data(self, hours: int = 24) -> List[Dict]:
        """Fetch comprehensive historical data."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1500  # Maximum allowed
        }
        
        try:
            print(f"Fetching {hours}h historical data from Binance...")
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            klines = response.json()
            
            formatted_data = []
            for kline in klines:
                formatted_data.append({
                    "timestamp": int(kline[0]),      # Open time
                    "open": float(kline[1]),
                    "high": float(kline[2]),
                    "low": float(kline[3]),
                    "close": float(kline[4]),
                    "volume": float(kline[5]),
                    "close_time": int(kline[6]),
                    "quote_volume": float(kline[7]),
                    "trades": int(kline[8])
                })
            
            print(f"SUCCESS: Fetched {len(formatted_data)} 1-minute bars")
            return formatted_data
            
        except Exception as e:
            print(f"ERROR: Failed to fetch historical data: {e}")
            return []
    
    def optimize_parameters_at_time(self, current_index: int) -> Dict:
        """Optimize parameters using only data available up to current_index."""
        if current_index < self.optimization_window + 50:
            return self.current_params
            
        # Get optimization window (past 12 hours only)
        start_idx = max(0, current_index - self.optimization_window)
        end_idx = current_index  # No future data!
        
        window_data = self.market_data[start_idx:end_idx]
        
        if len(window_data) < 100:
            return self.current_params
            
        start_time = time.perf_counter()
        
        # Convert to numpy for optimization
        closes = np.array([d["close"] for d in window_data])
        volumes = np.array([d["volume"] for d in window_data])
        
        # Optimize parameters
        best_params = optimize_parameters_numba(
            closes, volumes,
            ema_short_range=(7, 15),
            ema_long_range=(18, 30),
            rsi_period_range=(10, 20),
            rsi_oversold_range=(25.0, 35.0),
            rsi_overbought_range=(65.0, 75.0),
            volume_threshold_range=(1.1, 2.0),
            n_trials=25  # Reduced for speed
        )
        
        optimization_time = (time.perf_counter() - start_time) * 1000
        self.optimization_times.append(optimization_time)
        
        # Update current parameters
        new_params = {
            "ema_short": int(best_params[0]),
            "ema_long": int(best_params[1]),
            "rsi_period": int(best_params[2]),
            "rsi_oversold": best_params[3],
            "rsi_overbought": best_params[4],
            "volume_threshold": best_params[5],
            "score": best_params[6]
        }
        
        # Record parameter change
        if new_params != self.current_params:
            self.parameter_history.append({
                "timestamp": self.market_data[current_index]["timestamp"],
                "bar_index": current_index,
                "old_params": self.current_params.copy(),
                "new_params": new_params.copy(),
                "optimization_time_ms": optimization_time
            })
            
        self.current_params = new_params
        return new_params
    
    def compute_features_at_time(self, current_index: int) -> Optional[Dict]:
        """Compute features using only past data."""
        if current_index < 60:  # Need minimum history
            return None
            
        # Use only past data for feature computation
        lookback_data = self.market_data[max(0, current_index-200):current_index+1]
        
        if len(lookback_data) < 50:
            return None
            
        closes = np.array([d["close"] for d in lookback_data])
        volumes = np.array([d["volume"] for d in lookback_data])
        
        # Compute indicators
        ema_9 = fast_ema(closes, 9)[-1]
        ema_21 = fast_ema(closes, 21)[-1]
        rsi_14 = fast_rsi(closes, 14)[-1]
        
        # Volume ratio
        vol_ma = fast_ema(volumes, 20)[-1]
        volume_ratio = volumes[-1] / vol_ma if vol_ma > 0 else 1.0
        
        return {
            "close": closes[-1],
            "ema_9": ema_9,
            "ema_21": ema_21,
            "rsi_14": rsi_14,
            "volume_ratio": volume_ratio
        }
    
    def generate_signal(self, features: Dict, params: Dict) -> Optional[str]:
        """Generate trading signal with current parameters."""
        if not features:
            return None
            
        close = features["close"]
        ema_9 = features["ema_9"]
        ema_21 = features["ema_21"]
        rsi = features["rsi_14"]
        vol_ratio = features["volume_ratio"]
        
        # Long signals
        if (ema_9 > ema_21 and rsi < params["rsi_overbought"] and 
            vol_ratio > params["volume_threshold"]):
            return "long"
            
        elif rsi < params["rsi_oversold"] and vol_ratio > params["volume_threshold"]:
            return "long"
            
        # Short signals
        elif (ema_9 < ema_21 and rsi > params["rsi_oversold"] and 
              vol_ratio > params["volume_threshold"]):
            return "short"
            
        elif rsi > params["rsi_overbought"] and vol_ratio > params["volume_threshold"]:
            return "short"
            
        return None
    
    def execute_trade(self, signal: str, price: float, timestamp: int) -> bool:
        """Execute trade and update position."""
        if signal == "long" and self.position <= 0:
            # Close short or open long
            if self.position < 0:
                self._close_position(price, timestamp)
            self._open_position("long", price, timestamp)
            return True
            
        elif signal == "short" and self.position >= 0:
            # Close long or open short
            if self.position > 0:
                self._close_position(price, timestamp)
            self._open_position("short", price, timestamp)
            return True
            
        return False
    
    def _open_position(self, side: str, price: float, timestamp: int):
        """Open new position."""
        self.position = 1.0 if side == "long" else -1.0
        self.entry_price = price
        
    def _close_position(self, exit_price: float, timestamp: int):
        """Close current position and record trade."""
        if self.position == 0:
            return
            
        # Calculate PnL
        if self.position > 0:  # Close long
            pnl_pct = (exit_price - self.entry_price) / self.entry_price
        else:  # Close short
            pnl_pct = (self.entry_price - exit_price) / self.entry_price
            
        # Apply fees (0.02% maker + 0.04% taker)
        pnl_pct -= 0.0006
        
        # Record trade
        self.trades.append({
            "entry_time": timestamp - 60000,  # Approximate
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "pnl_usd": self.current_balance * pnl_pct,
            "parameters": self.current_params.copy()
        })
        
        # Update balance
        self.current_balance *= (1 + pnl_pct)
        
        # Reset position
        self.position = 0
        self.entry_price = 0
    
    async def run_backtest(self, hours: int = 12) -> BacktestResult:
        """Run comprehensive backtest."""
        print(f"\n{'='*60}")
        print(f"REALISTIC BACKTEST - {hours}H HISTORICAL DATA")
        print(f"{'='*60}")
        
        # Fetch historical data
        self.market_data = await self.fetch_historical_data(hours=hours + 2)  # Extra buffer
        
        if len(self.market_data) < 100:
            print("ERROR: Insufficient historical data")
            return None
            
        # Take exactly the requested hours from the end
        target_bars = hours * 60
        if len(self.market_data) > target_bars:
            self.market_data = self.market_data[-target_bars:]
            
        start_time = datetime.fromtimestamp(self.market_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(self.market_data[-1]["timestamp"] / 1000)
        
        print(f"Backtest Period: {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%Y-%m-%d %H:%M')}")
        print(f"Total Bars: {len(self.market_data)} (1-minute intervals)")
        print(f"Initial Balance: ${self.initial_balance:,.2f}")
        
        # Initialize with some history for first optimization
        initial_bars = min(self.optimization_window, len(self.market_data) // 2)
        
        print(f"\nStarting bar-by-bar simulation...")
        print(f"{'Bar':<6} | {'Time':<8} | {'Price':<10} | {'Signal':<6} | {'Position':<8} | {'Balance':<10} | {'Params'}")
        print("-" * 90)
        
        signals_generated = 0
        trades_executed = 0
        parameter_optimizations = 0
        
        # Main backtest loop - process each bar sequentially
        for i in range(initial_bars, len(self.market_data)):
            current_bar = self.market_data[i]
            current_price = current_bar["close"]
            current_time = datetime.fromtimestamp(current_bar["timestamp"] / 1000)
            
            # Optimize parameters periodically (every 60 minutes)
            minutes_since_start = (i - initial_bars)
            if minutes_since_start > 0 and minutes_since_start % self.optimization_interval == 0:
                old_params = self.current_params.copy()
                self.optimize_parameters_at_time(i)
                parameter_optimizations += 1
                
                if self.current_params != old_params:
                    param_str = f"EMA({self.current_params['ema_short']},{self.current_params['ema_long']})"
                else:
                    param_str = "No change"
            else:
                param_str = ""
            
            # Compute features using only past data
            features = self.compute_features_at_time(i)
            
            if features:
                # Generate signal
                signal = self.generate_signal(features, self.current_params)
                
                if signal:
                    signals_generated += 1
                    
                    # Execute trade
                    if self.execute_trade(signal, current_price, current_bar["timestamp"]):
                        trades_executed += 1
                        
                    signal_str = signal[:4].upper()
                else:
                    signal_str = "---"
            else:
                signal_str = "N/A"
            
            # Print periodic updates
            if i % 60 == 0 or signal or param_str:  # Every hour or when there's activity
                position_str = f"{self.position:+.1f}" if self.position != 0 else "Flat"
                time_str = current_time.strftime('%H:%M')
                
                print(f"{i:<6} | {time_str:<8} | ${current_price:<9.2f} | {signal_str:<6} | "
                      f"{position_str:<8} | ${self.current_balance:<9.2f} | {param_str}")
        
        # Close any remaining position
        if self.position != 0:
            final_price = self.market_data[-1]["close"]
            self._close_position(final_price, self.market_data[-1]["timestamp"])
        
        # Calculate final metrics
        return self._generate_backtest_result(start_time, end_time, hours, 
                                            signals_generated, trades_executed, parameter_optimizations)
    
    def _generate_backtest_result(self, start_time: datetime, end_time: datetime, 
                                hours: float, signals: int, executed: int, optimizations: int) -> BacktestResult:
        """Generate comprehensive backtest result."""
        
        # Trade statistics
        winning_trades = len([t for t in self.trades if t["pnl_pct"] > 0])
        losing_trades = len(self.trades) - winning_trades
        
        win_pnls = [t["pnl_pct"] for t in self.trades if t["pnl_pct"] > 0]
        loss_pnls = [t["pnl_pct"] for t in self.trades if t["pnl_pct"] < 0]
        
        avg_win = np.mean(win_pnls) if win_pnls else 0
        avg_loss = np.mean([abs(p) for p in loss_pnls]) if loss_pnls else 0
        
        # Calculate Sharpe and drawdown
        if len(self.trades) > 1:
            returns = np.array([t["pnl_pct"] for t in self.trades])
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365 * 24 * 60) if np.std(returns) > 0 else 0
            
            # Calculate max drawdown
            cumulative = np.cumsum(returns)
            running_max = np.maximum.accumulate(cumulative)
            drawdowns = running_max - cumulative
            max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0
        else:
            sharpe = 0
            max_drawdown = 0
        
        # Total performance
        total_pnl_pct = ((self.current_balance - self.initial_balance) / self.initial_balance) * 100
        win_rate = winning_trades / len(self.trades) if self.trades else 0
        avg_optimization_time = np.mean(self.optimization_times) if self.optimization_times else 0
        
        result = BacktestResult(
            symbol="BTCUSDT",
            start_time=start_time.strftime('%Y-%m-%d %H:%M:%S'),
            end_time=end_time.strftime('%Y-%m-%d %H:%M:%S'),
            duration_hours=hours,
            total_bars=len(self.market_data),
            total_pnl_pct=total_pnl_pct,
            sharpe_ratio=sharpe,
            max_drawdown_pct=max_drawdown * 100,
            win_rate=win_rate,
            total_trades=len(self.trades),
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            avg_win_pct=avg_win * 100,
            avg_loss_pct=avg_loss * 100,
            parameter_changes=len(self.parameter_history),
            avg_optimization_time_ms=avg_optimization_time,
            trades=self.trades,
            parameter_history=self.parameter_history
        )
        
        return result


def print_backtest_results(result: BacktestResult):
    """Print detailed backtest results."""
    print(f"\n{'='*60}")
    print(f"BACKTEST RESULTS SUMMARY")
    print(f"{'='*60}")
    
    print(f"\nTIMEFRAME:")
    print(f"   Period: {result.start_time} -> {result.end_time}")
    print(f"   Duration: {result.duration_hours:.1f} hours ({result.total_bars:,} bars)")
    
    print(f"\nPERFORMANCE:")
    print(f"   Total Return: {result.total_pnl_pct:+.2f}%")
    print(f"   Sharpe Ratio: {result.sharpe_ratio:.2f}")
    print(f"   Max Drawdown: {result.max_drawdown_pct:.2f}%")
    print(f"   Win Rate: {result.win_rate:.1%}")
    
    print(f"\nTRADING ACTIVITY:")
    print(f"   Total Trades: {result.total_trades}")
    print(f"   Winning Trades: {result.winning_trades}")
    print(f"   Losing Trades: {result.losing_trades}")
    print(f"   Avg Win: {result.avg_win_pct:+.2f}%")
    print(f"   Avg Loss: {result.avg_loss_pct:-.2f}%")
    
    print(f"\nSYSTEM PERFORMANCE:")
    print(f"   Parameter Changes: {result.parameter_changes}")
    print(f"   Avg Optimization Time: {result.avg_optimization_time_ms:.1f}ms")
    
    if result.trades:
        print(f"\nTRADE DETAILS (Last 5):")
        print(f"   {'Time':<8} | {'Side':<5} | {'Entry':<9} | {'Exit':<9} | {'PnL%':<7} | {'PnL$':<8}")
        print("   " + "-"*55)
        
        for trade in result.trades[-5:]:
            entry_time = datetime.fromtimestamp(trade["entry_time"] / 1000).strftime('%H:%M')
            side = trade["side"][:4].upper()
            entry_price = trade["entry_price"]
            exit_price = trade["exit_price"]
            pnl_pct = trade["pnl_pct"] * 100
            pnl_usd = trade["pnl_usd"]
            
            print(f"   {entry_time:<8} | {side:<5} | ${entry_price:<8.2f} | ${exit_price:<8.2f} | "
                  f"{pnl_pct:+6.2f}% | ${pnl_usd:+7.2f}")
    
    # Performance assessment
    print(f"\nASSESSMENT:")
    if result.total_pnl_pct > 2:
        print("   [EXCELLENT] Strong positive returns!")
    elif result.total_pnl_pct > 0:
        print("   [PROFITABLE] Positive returns achieved")
    elif result.total_pnl_pct > -2:
        print("   [BREAKEVEN] Minor losses, needs optimization")
    else:
        print("   [POOR] Significant losses, major revision needed")
    
    if result.win_rate > 0.6:
        print("   [OK] High win rate (>60%)")
    elif result.win_rate > 0.4:
        print("   [MODERATE] Moderate win rate (40-60%)")
    else:
        print("   [POOR] Low win rate (<40%)")
    
    if result.sharpe_ratio > 1.0:
        print("   [EXCELLENT] Excellent risk-adjusted returns (Sharpe >1.0)")
    elif result.sharpe_ratio > 0.5:
        print("   [MODERATE] Moderate risk-adjusted returns (Sharpe 0.5-1.0)")
    else:
        print("   [POOR] Poor risk-adjusted returns (Sharpe <0.5)")


async def main():
    """Run comprehensive backtest."""
    print("BTC Agent - Realistic Backtesting Engine")
    print("No Future Data Leakage - Sequential Processing")
    print("=" * 60)
    
    backtester = RealisticBacktester(initial_balance=10000.0)
    
    try:
        # Run 12-hour backtest
        result = await backtester.run_backtest(hours=12)
        
        if result:
            print_backtest_results(result)
            
            # Save detailed results
            result_data = {
                "summary": {
                    "total_pnl_pct": result.total_pnl_pct,
                    "sharpe_ratio": result.sharpe_ratio,
                    "max_drawdown_pct": result.max_drawdown_pct,
                    "win_rate": result.win_rate,
                    "total_trades": result.total_trades,
                    "parameter_changes": result.parameter_changes
                },
                "trades": result.trades,
                "parameter_history": result.parameter_history
            }
            
            with open("realistic_backtest_results.json", "w") as f:
                json.dump(result_data, f, indent=2, default=str)
                
            print(f"\nDetailed results saved to: realistic_backtest_results.json")
        
    except KeyboardInterrupt:
        print("\nBacktest interrupted by user")
    except Exception as e:
        print(f"\nBacktest failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())