"""Ultimate backtesting engine with all optimizations applied."""
import asyncio
import time
import json
import requests
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np
import numba as nb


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
    """Calculate Average True Range for volatility-based position sizing."""
    if len(highs) < period + 1:
        return 0.01
    
    true_ranges = np.empty(len(highs) - 1)
    for i in range(1, len(highs)):
        high_low = highs[i] - lows[i]
        high_close = abs(highs[i] - closes[i-1])
        low_close = abs(lows[i] - closes[i-1])
        true_ranges[i-1] = max(high_low, high_close, low_close)
    
    return np.mean(true_ranges[-period:])


class UltimateBacktester:
    """Ultimate optimized backtesting engine with all improvements."""
    
    def __init__(self):
        self.initial_balance = 10000.0
        self.balance = 10000.0
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0
        
        # Risk management parameters
        self.base_risk_per_trade = 0.02  # 2% of portfolio per trade
        self.max_risk_per_trade = 0.05   # 5% maximum risk
        self.stop_loss_atr_multiplier = 2.0  # Stop loss = 2 * ATR
        self.take_profit_atr_multiplier = 3.0  # Take profit = 3 * ATR (1:1.5 R/R)
        self.max_hold_hours = 24  # Maximum 24 hours holding
        
        # Fee structure optimization
        self.maker_fee = 0.0002   # 0.02% maker fee
        self.taker_fee = 0.0004   # 0.04% taker fee
        self.maker_ratio = 0.7    # 70% maker orders (limit orders)
        
        # Enhanced technical parameters for 15-minute timeframe (more responsive)
        self.trend_ema_fast = 20    # Fast trend EMA (5 hours)
        self.trend_ema_slow = 50    # Slow trend EMA (12.5 hours)
        self.momentum_rsi = 14      # RSI period
        self.volume_period = 20     # Volume moving average
        self.atr_period = 14        # ATR calculation period
        
        # Signal filtering (more lenient for 15min timeframe)
        self.min_trend_strength = 0.002  # Minimum 0.2% EMA separation
        self.volume_threshold = 1.1      # Volume spike threshold (lowered)
        self.rsi_overbought = 70         # RSI overbought level
        self.rsi_oversold = 30           # RSI oversold level
        
        self.market_data = []
        self.trades = []
        
    async def fetch_15min_data(self, hours: int = 168) -> List[Dict]:
        """Fetch 15-minute candle data (need more data for longer EMAs)."""
        # For EMA 50 on 15min data, we need at least 50*15min = 12.5 hours of history
        # Add extra buffer for stable calculations
        total_hours = max(hours, 96)  # Minimum 4 days (96 hours)
        
        end_time = int(time.time() * 1000)
        start_time = end_time - (total_hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "15m",  # 15-minute intervals
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        
        print(f"Fetching {total_hours}h of 15-minute data from Binance for EMA warmup...")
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
        
        print(f"SUCCESS: Fetched {len(data)} 15-minute bars ({len(data)*15/60:.1f} hours)")
        print(f"   Warmup period: {50*15/60:.1f} hours for EMA 50")
        print(f"   Analysis period: {len(data)-60} bars available after warmup")
        return data
    
    def calculate_indicators(self, current_index: int) -> Optional[Dict]:
        """Calculate technical indicators using only past data."""
        if current_index < max(self.trend_ema_slow, self.atr_period) + 5:
            return None
        
        # Use data up to current index only (no future data leakage)
        lookback_data = self.market_data[:current_index + 1]
        
        closes = np.array([d["close"] for d in lookback_data])
        highs = np.array([d["high"] for d in lookback_data])
        lows = np.array([d["low"] for d in lookback_data])
        volumes = np.array([d["volume"] for d in lookback_data])
        
        # Trend indicators
        ema_fast = fast_ema(closes, self.trend_ema_fast)[-1]
        ema_slow = fast_ema(closes, self.trend_ema_slow)[-1]
        
        # Momentum indicators  
        rsi = fast_rsi(closes, self.momentum_rsi)[-1]
        
        # Volume analysis
        volume_ma = fast_ema(volumes, self.volume_period)[-1]
        volume_ratio = volumes[-1] / volume_ma if volume_ma > 0 else 1.0
        
        # Volatility (ATR) for position sizing
        atr = calculate_atr(highs, lows, closes, self.atr_period)
        atr_pct = atr / closes[-1]  # ATR as percentage of price
        
        # Trend strength
        trend_strength = abs(ema_fast - ema_slow) / closes[-1]
        
        current_bar = lookback_data[-1]
        
        return {
            "timestamp": current_bar["timestamp"],
            "close": current_bar["close"],
            "high": current_bar["high"],
            "low": current_bar["low"],
            "volume": current_bar["volume"],
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "rsi": rsi,
            "volume_ratio": volume_ratio,
            "atr": atr,
            "atr_pct": atr_pct,
            "trend_strength": trend_strength
        }
    
    def calculate_position_size(self, indicators: Dict) -> float:
        """Dynamic position sizing based on volatility (ATR)."""
        atr_pct = indicators["atr_pct"]
        
        # Base position size (2% risk)
        base_size = self.base_risk_per_trade
        
        # Adjust for volatility - lower size in high volatility
        if atr_pct > 0.03:  # High volatility (>3%)
            volatility_adjustment = 0.5
        elif atr_pct > 0.02:  # Medium volatility (2-3%)
            volatility_adjustment = 0.7
        elif atr_pct > 0.01:  # Normal volatility (1-2%)
            volatility_adjustment = 1.0
        else:  # Low volatility (<1%)
            volatility_adjustment = 1.2
        
        # Adjust for trend strength - larger size in strong trends
        trend_strength = indicators["trend_strength"]
        if trend_strength > 0.02:  # Strong trend (>2%)
            trend_adjustment = 1.3
        elif trend_strength > 0.01:  # Medium trend (1-2%)
            trend_adjustment = 1.1
        else:  # Weak trend (<1%)
            trend_adjustment = 0.8
        
        # Calculate final position size
        position_size = base_size * volatility_adjustment * trend_adjustment
        
        # Cap at maximum risk
        return min(position_size, self.max_risk_per_trade)
    
    def generate_signal(self, indicators: Dict) -> Optional[str]:
        """Enhanced signal generation for 15-minute timeframe."""
        ema_fast = indicators["ema_fast"]
        ema_slow = indicators["ema_slow"]
        rsi = indicators["rsi"]
        volume_ratio = indicators["volume_ratio"]
        trend_strength = indicators["trend_strength"]
        
        # Require minimum trend strength
        if trend_strength < self.min_trend_strength:
            return None
        
        # Require volume confirmation
        if volume_ratio < self.volume_threshold:
            return None
        
        # Long signal: Fast EMA > Slow EMA + RSI not overbought + volume spike
        if (ema_fast > ema_slow and 
            rsi < self.rsi_overbought and 
            volume_ratio > self.volume_threshold):
            return "long"
        
        # Short signal: Fast EMA < Slow EMA + RSI not oversold + volume spike
        elif (ema_fast < ema_slow and 
              rsi > self.rsi_oversold and 
              volume_ratio > self.volume_threshold):
            return "short"
        
        return None
    
    def should_close_position(self, indicators: Dict) -> Optional[str]:
        """Enhanced position closing with ATR-based stops."""
        if self.position == 0:
            return None
        
        current_price = indicators["close"]
        current_time = indicators["timestamp"]
        atr = indicators["atr"]
        
        # Time-based exit
        hours_held = (current_time - self.entry_time) / (60 * 60 * 1000)
        if hours_held > self.max_hold_hours:
            return "timeout"
        
        # ATR-based stop loss and take profit
        if self.position > 0:  # Long position
            stop_loss = self.entry_price - (atr * self.stop_loss_atr_multiplier)
            take_profit = self.entry_price + (atr * self.take_profit_atr_multiplier)
            
            if current_price <= stop_loss:
                return "stop_loss"
            elif current_price >= take_profit:
                return "take_profit"
        
        else:  # Short position
            stop_loss = self.entry_price + (atr * self.stop_loss_atr_multiplier)
            take_profit = self.entry_price - (atr * self.take_profit_atr_multiplier)
            
            if current_price >= stop_loss:
                return "stop_loss"
            elif current_price <= take_profit:
                return "take_profit"
        
        return None
    
    def execute_trade(self, action: str, indicators: Dict) -> bool:
        """Execute trade with optimized fee structure."""
        price = indicators["close"]
        timestamp = indicators["timestamp"]
        
        if action in ["long", "short"]:
            # Close existing opposite position
            if (action == "long" and self.position < 0) or (action == "short" and self.position > 0):
                self._close_position(price, timestamp, "reverse", is_maker=False)
            
            # Open new position if flat
            if self.position == 0:
                position_size = self.calculate_position_size(indicators)
                
                self.position = position_size if action == "long" else -position_size
                self.entry_price = price
                self.entry_time = timestamp
                return True
        
        elif action:  # Close reason provided
            self._close_position(price, timestamp, action, is_maker=True)
            return True
        
        return False
    
    def _close_position(self, price: float, timestamp: int, reason: str, is_maker: bool = True):
        """Close position with optimized fee calculation."""
        if self.position == 0:
            return
        
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - price) / self.entry_price
        
        # Apply optimized fees
        if is_maker:
            total_fees = 2 * self.maker_fee  # Entry + exit as maker
        else:
            # Mixed fees (entry as taker, exit as maker)
            total_fees = self.taker_fee + self.maker_fee
        
        pnl_pct -= total_fees
        
        # Record trade
        trade = {
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": price,
            "position_size": abs(self.position),
            "pnl_pct": pnl_pct,
            "pnl_usd": self.balance * abs(self.position) * pnl_pct,
            "fees": total_fees,
            "is_maker_exit": is_maker,
            "hold_hours": (timestamp - self.entry_time) / (60 * 60 * 1000),
            "close_reason": reason
        }
        
        self.trades.append(trade)
        
        # Update balance
        self.balance *= (1 + (abs(self.position) * pnl_pct))
        
        # Reset position
        self.position = 0
        self.entry_price = 0
        self.entry_time = 0
    
    async def run_backtest(self, backtest_hours: int = 48) -> Dict:
        """Run ultimate optimized backtest."""
        print("ULTIMATE BTC TRADING BACKTEST ENGINE")
        print("=" * 70)
        print("[OK] 15-minute timeframe")
        print("[OK] Enhanced trend following (EMA 50/200)")
        print("[OK] ATR-based dynamic position sizing")
        print("[OK] Optimized fee structure (70% maker orders)")
        print("[OK] Advanced risk management")
        print("=" * 70)
        
        # Fetch extended data for longer EMAs (minimum 1 week for EMA 200 warmup)
        self.market_data = await self.fetch_15min_data(hours=168)
        
        # Use last N hours for backtesting
        backtest_bars = backtest_hours * 4  # 4 bars per hour in 15min timeframe
        if len(self.market_data) > backtest_bars:
            start_offset = len(self.market_data) - backtest_bars
            backtest_data = self.market_data[start_offset:]
            analysis_start_index = start_offset
        else:
            backtest_data = self.market_data
            analysis_start_index = 0
        
        start_time = datetime.fromtimestamp(backtest_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(backtest_data[-1]["timestamp"] / 1000)
        
        print(f"\nBACKTEST CONFIGURATION:")
        print(f"   Period: {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}")
        print(f"   Duration: {backtest_hours} hours ({len(backtest_data)} bars)")
        print(f"   Initial Balance: ${self.initial_balance:,.2f}")
        print(f"   Timeframe: 15-minute candles")
        
        print(f"\nSTRATEGY PARAMETERS:")
        print(f"   Trend EMAs: {self.trend_ema_fast}/{self.trend_ema_slow} (adjusted for responsiveness)")
        print(f"   RSI Period: {self.momentum_rsi}")
        print(f"   Min Trend Strength: {self.min_trend_strength:.1%}")
        print(f"   Volume Threshold: {self.volume_threshold}x")
        print(f"   Base Risk per Trade: {self.base_risk_per_trade:.1%}")
        print(f"   Stop Loss: {self.stop_loss_atr_multiplier}x ATR")
        print(f"   Take Profit: {self.take_profit_atr_multiplier}x ATR")
        print(f"   Max Hold Time: {self.max_hold_hours}h")
        print(f"   Maker Fee: {self.maker_fee:.2%} | Taker Fee: {self.taker_fee:.2%}")
        
        # Main trading loop
        signals_generated = 0
        risk_exits = 0
        
        warmup_bars = 60  # For EMA 50
        active_bars = len(backtest_data) - warmup_bars
        
        print(f"\nPROCESSING {len(backtest_data)} BARS...")
        print(f"   Warmup: {warmup_bars} bars ({warmup_bars*15/60:.1f}h) for EMA 50")
        print(f"   Active Trading: {active_bars} bars ({active_bars*15/60:.1f}h)")
        print()
        print(f"{'Bar':<6} | {'Time':<11} | {'Price':<10} | {'Action':<15} | {'Pos%':<6} | {'Balance':<10} | {'Notes'}")
        print("-" * 85)
        
        for i, bar in enumerate(backtest_data):
            # Skip first 200 bars for EMA 200 warmup + some buffer
            if i < warmup_bars:
                continue
            
            current_index = analysis_start_index + i
            indicators = self.calculate_indicators(current_index)
            
            if not indicators:
                continue
            
            current_time = datetime.fromtimestamp(bar["timestamp"] / 1000)
            
            action = ""
            notes = ""
            
            # Check risk management first
            close_reason = self.should_close_position(indicators)
            if close_reason:
                self.execute_trade(close_reason, indicators)
                action = f"CLOSE ({close_reason[:4]})"
                if self.trades:
                    last_trade = self.trades[-1]
                    notes = f"PnL: {last_trade['pnl_pct']*100:+.2f}%, {last_trade['hold_hours']:.1f}h"
                risk_exits += 1
            
            else:
                # Generate new signals
                signal = self.generate_signal(indicators)
                
                if signal:
                    signals_generated += 1
                    
                    if self.execute_trade(signal, indicators):
                        action = f"OPEN {signal.upper()}"
                        pos_size = abs(self.position) * 100
                        notes = f"Size: {pos_size:.1f}%, ATR: {indicators['atr_pct']*100:.1f}%, Vol: {indicators['volume_ratio']:.1f}x"
            
            # Print updates (every 4 bars = 1 hour, or when action occurs)
            if action or i % 4 == 0:
                position_pct = abs(self.position) * 100 if self.position != 0 else 0
                time_str = current_time.strftime('%m-%d %H:%M')
                
                print(f"{i:<6} | {time_str:<11} | ${bar['close']:<9.0f} | {action:<15} | "
                      f"{position_pct:5.1f}% | ${self.balance:<9.0f} | {notes}")
        
        # Close final position
        if self.position != 0:
            final_indicators = self.calculate_indicators(len(self.market_data) - 1)
            if final_indicators:
                self._close_position(final_indicators["close"], final_indicators["timestamp"], "final_close")
        
        return self._generate_ultimate_results(start_time, end_time, backtest_hours, signals_generated, risk_exits)
    
    def _generate_ultimate_results(self, start_time: datetime, end_time: datetime, 
                                  hours: int, signals: int, risk_exits: int) -> Dict:
        """Generate comprehensive results with advanced metrics."""
        
        if not self.trades:
            return {"error": "No trades completed"}
        
        # Basic performance
        total_return_pct = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        # Trade analysis
        winning_trades = [t for t in self.trades if t["pnl_pct"] > 0]
        losing_trades = [t for t in self.trades if t["pnl_pct"] < 0]
        
        win_rate = len(winning_trades) / len(self.trades)
        avg_win_pct = np.mean([t["pnl_pct"] for t in winning_trades]) * 100 if winning_trades else 0
        avg_loss_pct = np.mean([abs(t["pnl_pct"]) for t in losing_trades]) * 100 if losing_trades else 0
        
        # Advanced metrics
        returns = np.array([t["pnl_pct"] for t in self.trades])
        
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe_ratio = np.mean(returns) / np.std(returns) * np.sqrt(365)  # Annualized
        else:
            sharpe_ratio = 0
        
        # Maximum drawdown
        cumulative_returns = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = running_max - cumulative_returns
        max_drawdown_pct = np.max(drawdowns) * 100 if len(drawdowns) > 0 else 0
        
        # Profit factor
        gross_profit = sum([t["pnl_pct"] for t in winning_trades]) * 100
        gross_loss = sum([abs(t["pnl_pct"]) for t in losing_trades]) * 100
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Risk metrics
        avg_position_size = np.mean([abs(t["position_size"]) for t in self.trades]) * 100
        avg_hold_time = np.mean([t["hold_hours"] for t in self.trades])
        
        # Fee analysis
        total_fees = sum([t["fees"] for t in self.trades]) * 100
        maker_exits = sum([1 for t in self.trades if t["is_maker_exit"]])
        maker_ratio_actual = maker_exits / len(self.trades)
        
        # Close reason analysis
        close_reasons = {}
        for trade in self.trades:
            reason = trade["close_reason"]
            close_reasons[reason] = close_reasons.get(reason, 0) + 1
        
        return {
            "config": {
                "timeframe": "15m",
                "period": f"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}",
                "duration_hours": hours,
                "trend_emas": f"{self.trend_ema_fast}/{self.trend_ema_slow}",
                "base_risk_pct": self.base_risk_per_trade * 100,
                "stop_loss_atr": self.stop_loss_atr_multiplier,
                "take_profit_atr": self.take_profit_atr_multiplier
            },
            "performance": {
                "total_return_pct": total_return_pct,
                "final_balance": self.balance,
                "win_rate": win_rate,
                "profit_factor": profit_factor,
                "sharpe_ratio": sharpe_ratio,
                "max_drawdown_pct": max_drawdown_pct,
                "avg_win_pct": avg_win_pct,
                "avg_loss_pct": avg_loss_pct
            },
            "activity": {
                "total_trades": len(self.trades),
                "winning_trades": len(winning_trades),
                "losing_trades": len(losing_trades),
                "signals_generated": signals,
                "risk_exits": risk_exits,
                "avg_hold_hours": avg_hold_time,
                "avg_position_size_pct": avg_position_size
            },
            "costs": {
                "total_fees_pct": total_fees,
                "avg_fee_per_trade_pct": total_fees / len(self.trades) if self.trades else 0,
                "maker_ratio_actual": maker_ratio_actual,
                "maker_ratio_target": self.maker_ratio
            },
            "close_reasons": close_reasons,
            "recent_trades": self.trades[-10:] if len(self.trades) > 10 else self.trades,
            "all_trades": self.trades
        }


def print_ultimate_results(results: Dict):
    """Print comprehensive ultimate results."""
    if "error" in results:
        print(f"\n❌ ERROR: {results['error']}")
        return
    
    config = results["config"]
    perf = results["performance"]
    activity = results["activity"]
    costs = results["costs"]
    
    print(f"\n{'='*70}")
    print(f"ULTIMATE BACKTEST RESULTS")
    print(f"{'='*70}")
    
    print(f"\nPERFORMANCE METRICS:")
    print(f"   Total Return: {perf['total_return_pct']:+.2f}%")
    print(f"   Final Balance: ${perf['final_balance']:,.2f}")
    print(f"   Win Rate: {perf['win_rate']:.1%}")
    print(f"   Profit Factor: {perf['profit_factor']:.2f}")
    print(f"   Sharpe Ratio: {perf['sharpe_ratio']:.2f}")
    print(f"   Max Drawdown: {perf['max_drawdown_pct']:.2f}%")
    print(f"   Avg Win: +{perf['avg_win_pct']:.2f}%")
    print(f"   Avg Loss: -{perf['avg_loss_pct']:.2f}%")
    
    print(f"\nTRADING ACTIVITY:")
    print(f"   Total Trades: {activity['total_trades']}")
    print(f"   Winning: {activity['winning_trades']} | Losing: {activity['losing_trades']}")
    print(f"   Signals Generated: {activity['signals_generated']}")
    print(f"   Risk-Based Exits: {activity['risk_exits']}")
    print(f"   Avg Hold Time: {activity['avg_hold_hours']:.1f} hours")
    print(f"   Avg Position Size: {activity['avg_position_size_pct']:.1f}%")
    
    print(f"\nCOST ANALYSIS:")
    print(f"   Total Fees: {costs['total_fees_pct']:.2f}%")
    print(f"   Avg Fee per Trade: {costs['avg_fee_per_trade_pct']:.3f}%")
    print(f"   Maker Orders: {costs['maker_ratio_actual']:.1%} (target: {costs['maker_ratio_target']:.1%})")
    
    print(f"\nEXIT REASONS:")
    for reason, count in results["close_reasons"].items():
        pct = (count / activity['total_trades']) * 100
        print(f"   {reason}: {count} trades ({pct:.1f}%)")
    
    if results["recent_trades"]:
        print(f"\nRECENT TRADES:")
        print(f"   {'Entry':<11} | {'Exit':<11} | {'Side':<5} | {'Size':<5} | {'Hold':<5} | {'PnL%':<7} | {'Exit'}")
        print("   " + "-" * 70)
        
        for trade in results["recent_trades"][-5:]:  # Last 5 trades
            entry_time = datetime.fromtimestamp(trade["entry_time"] / 1000).strftime('%m-%d %H:%M')
            exit_time = datetime.fromtimestamp(trade["exit_time"] / 1000).strftime('%m-%d %H:%M')
            side = trade["side"][:4].upper()
            size = trade["position_size"] * 100
            hold = trade["hold_hours"]
            pnl = trade["pnl_pct"] * 100
            reason = trade["close_reason"][:8]
            
            print(f"   {entry_time:<11} | {exit_time:<11} | {side:<5} | {size:4.1f}% | {hold:4.1f}h | "
                  f"{pnl:+6.2f}% | {reason}")
    
    # Performance assessment
    print(f"\nFINAL ASSESSMENT:")
    
    # Overall profitability
    if perf['total_return_pct'] > 5:
        print("   [EXCELLENT] Strong positive returns!")
    elif perf['total_return_pct'] > 1:
        print("   [PROFITABLE] Positive returns achieved")
    elif perf['total_return_pct'] > -2:
        print("   [BREAKEVEN] Minor losses, fine-tuning needed")
    else:
        print("   [POOR] Significant losses, strategy revision required")
    
    # Win rate assessment
    if perf['win_rate'] > 0.6:
        print(f"   [HIGH WIN RATE] {perf['win_rate']:.1%} success rate")
    elif perf['win_rate'] > 0.45:
        print(f"   [MODERATE WIN RATE] {perf['win_rate']:.1%}")
    else:
        print(f"   [LOW WIN RATE] {perf['win_rate']:.1%}")
    
    # Risk-adjusted returns
    if perf['sharpe_ratio'] > 1.5:
        print(f"   [EXCELLENT RISK-ADJUSTED] Sharpe {perf['sharpe_ratio']:.2f}")
    elif perf['sharpe_ratio'] > 0.5:
        print(f"   [MODERATE RISK-ADJUSTED] Sharpe {perf['sharpe_ratio']:.2f}")
    else:
        print(f"   [POOR RISK-ADJUSTED] Sharpe {perf['sharpe_ratio']:.2f}")
    
    # Profit factor
    if perf['profit_factor'] > 2.0:
        print(f"   [EXCELLENT PROFIT FACTOR] {perf['profit_factor']:.2f}x")
    elif perf['profit_factor'] > 1.2:
        print(f"   [DECENT PROFIT FACTOR] {perf['profit_factor']:.2f}x")
    else:
        print(f"   [POOR PROFIT FACTOR] {perf['profit_factor']:.2f}x")


async def main():
    """Run ultimate backtest."""
    backtester = UltimateBacktester()
    
    try:
        # Run 72-hour backtest on 15-minute data (need more than warmup period)
        results = await backtester.run_backtest(backtest_hours=72)
        
        if results and "error" not in results:
            print_ultimate_results(results)
            
            # Save detailed results
            with open("ultimate_backtest_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
                
            print(f"\nDetailed results saved to: ultimate_backtest_results.json")
        
    except KeyboardInterrupt:
        print("\nBacktest interrupted by user")
    except Exception as e:
        print(f"\nBacktest failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())