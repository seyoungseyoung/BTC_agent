"""Improved backtesting engine with better signal filtering."""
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


class ImprovedBacktester:
    """Improved backtesting engine with better risk management."""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        
        # Signal filtering
        self.last_signal_time = 0
        self.signal_cooldown_minutes = 10  # 10분 쿨다운 (완화)
        self.min_move_threshold = 0.0015  # 0.15% 최소 움직임 (완화)
        
        # Risk management
        self.max_position_size = 0.02  # 최대 2% 위험
        self.stop_loss_pct = 0.003  # 0.3% 손절 (완화)
        self.take_profit_pct = 0.006  # 0.6% 익절 (1:2 Risk/Reward)
        
        # Parameters - balanced for 1-minute data
        self.current_params = {
            "ema_short": 12,  # 중간값 사용
            "ema_long": 26,   # 중간값 사용
            "rsi_period": 14,  # 표준값
            "rsi_oversold": 30.0,  # 표준값
            "rsi_overbought": 70.0,  # 표준값
            "volume_threshold": 1.5  # 중간값 사용
        }
        
        # Tracking
        self.trades = []
        self.market_data = []
        
    async def fetch_historical_data(self, hours: int = 24) -> List[Dict]:
        """Fetch historical data from Binance."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1500
        }
        
        try:
            print(f"Fetching {hours}h historical data from Binance...")
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()
            
            klines = response.json()
            
            formatted_data = []
            for kline in klines:
                formatted_data.append({
                    "timestamp": int(kline[0]),
                    "open": float(kline[1]),
                    "high": float(kline[2]),
                    "low": float(kline[3]),
                    "close": float(kline[4]),
                    "volume": float(kline[5]),
                })
            
            print(f"SUCCESS: Fetched {len(formatted_data)} 1-minute bars")
            return formatted_data
            
        except Exception as e:
            print(f"ERROR: Failed to fetch data: {e}")
            return []
    
    def compute_features_at_time(self, current_index: int) -> Optional[Dict]:
        """Compute technical indicators."""
        if current_index < 100:
            return None
            
        # Use more data for stable indicators
        lookback_data = self.market_data[max(0, current_index-300):current_index+1]
        
        if len(lookback_data) < 60:
            return None
            
        closes = np.array([d["close"] for d in lookback_data])
        volumes = np.array([d["volume"] for d in lookback_data])
        
        # Calculate indicators
        ema_12 = fast_ema(closes, 12)[-1]
        ema_26 = fast_ema(closes, 26)[-1]
        rsi_14 = fast_rsi(closes, 14)[-1]
        
        # Volume analysis
        vol_ma_20 = fast_ema(volumes, 20)[-1]
        volume_ratio = volumes[-1] / vol_ma_20 if vol_ma_20 > 0 else 1.0
        
        # Price momentum (5-minute)
        if len(closes) >= 5:
            momentum_5min = (closes[-1] - closes[-5]) / closes[-5]
        else:
            momentum_5min = 0
            
        # Volatility (20-period ATR approximation)
        if len(lookback_data) >= 20:
            highs = np.array([d["high"] for d in lookback_data[-20:]])
            lows = np.array([d["low"] for d in lookback_data[-20:]])
            true_range = highs - lows
            atr = np.mean(true_range)
            volatility = atr / closes[-1]
        else:
            volatility = 0.01
        
        return {
            "close": closes[-1],
            "ema_12": ema_12,
            "ema_26": ema_26,
            "rsi_14": rsi_14,
            "volume_ratio": volume_ratio,
            "momentum_5min": momentum_5min,
            "volatility": volatility,
            "timestamp": lookback_data[-1]["timestamp"]
        }
    
    def generate_signal(self, features: Dict) -> Optional[str]:
        """Generate trading signal with improved filtering."""
        if not features:
            return None
            
        current_time = features["timestamp"]
        
        # Cooldown check
        if self.last_signal_time and (current_time - self.last_signal_time) < (self.signal_cooldown_minutes * 60 * 1000):
            return None
        
        close = features["close"]
        ema_12 = features["ema_12"]
        ema_26 = features["ema_26"]
        rsi = features["rsi_14"]
        vol_ratio = features["volume_ratio"]
        momentum = features["momentum_5min"]
        volatility = features["volatility"]
        
        # Minimum movement threshold
        if abs(momentum) < self.min_move_threshold:
            return None
        
        # Multiple condition checks for LONG
        long_conditions = [
            ema_12 > ema_26,  # Uptrend
            rsi < self.current_params["rsi_overbought"],  # Not overbought
            vol_ratio > self.current_params["volume_threshold"],  # Volume spike
            momentum > self.min_move_threshold,  # Positive momentum
            volatility > 0.001  # Minimum volatility
        ]
        
        # Multiple condition checks for SHORT  
        short_conditions = [
            ema_12 < ema_26,  # Downtrend
            rsi > self.current_params["rsi_oversold"],  # Not oversold
            vol_ratio > self.current_params["volume_threshold"],  # Volume spike
            momentum < -self.min_move_threshold,  # Negative momentum
            volatility > 0.001  # Minimum volatility
        ]
        
        # RSI extreme conditions (강화된 조건)
        if rsi < self.current_params["rsi_oversold"] and vol_ratio > 2.5:
            if momentum > 0 and all(long_conditions[:-1]):  # 모멘텀이 양수일 때만
                self.last_signal_time = current_time
                return "long"
                
        elif rsi > self.current_params["rsi_overbought"] and vol_ratio > 2.5:
            if momentum < 0 and all(short_conditions[:-1]):  # 모멘텀이 음수일 때만
                self.last_signal_time = current_time
                return "short"
        
        # EMA crossover signals (모든 조건 만족 시만)
        if all(long_conditions):
            self.last_signal_time = current_time
            return "long"
            
        elif all(short_conditions):
            self.last_signal_time = current_time
            return "short"
            
        return None
    
    def execute_trade(self, signal: str, price: float, timestamp: int) -> bool:
        """Execute trade with proper risk management."""
        if signal == "long" and self.position <= 0:
            if self.position < 0:
                self._close_position(price, timestamp, "signal_change")
            self._open_position("long", price, timestamp)
            return True
            
        elif signal == "short" and self.position >= 0:
            if self.position > 0:
                self._close_position(price, timestamp, "signal_change")
            self._open_position("short", price, timestamp)
            return True
            
        return False
    
    def check_stop_conditions(self, current_price: float, timestamp: int) -> bool:
        """Check if stop loss or take profit should trigger."""
        if self.position == 0:
            return False
        
        if self.position > 0:  # Long position
            if current_price <= self.stop_loss:
                self._close_position(current_price, timestamp, "stop_loss")
                return True
            elif current_price >= self.take_profit:
                self._close_position(current_price, timestamp, "take_profit")
                return True
                
        else:  # Short position
            if current_price >= self.stop_loss:
                self._close_position(current_price, timestamp, "stop_loss")
                return True
            elif current_price <= self.take_profit:
                self._close_position(current_price, timestamp, "take_profit")
                return True
                
        return False
    
    def _open_position(self, side: str, price: float, timestamp: int):
        """Open position with stop loss and take profit."""
        self.position = 1.0 if side == "long" else -1.0
        self.entry_price = price
        
        if side == "long":
            self.stop_loss = price * (1 - self.stop_loss_pct)
            self.take_profit = price * (1 + self.take_profit_pct)
        else:
            self.stop_loss = price * (1 + self.stop_loss_pct)
            self.take_profit = price * (1 - self.take_profit_pct)
    
    def _close_position(self, exit_price: float, timestamp: int, reason: str = "signal"):
        """Close position and record trade."""
        if self.position == 0:
            return
            
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (exit_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - exit_price) / self.entry_price
            
        # Apply fees (0.06% total)
        pnl_pct -= 0.0006
        
        # Record trade
        self.trades.append({
            "entry_time": timestamp - 60000,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "pnl_usd": self.current_balance * pnl_pct,
            "reason": reason,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit
        })
        
        # Update balance
        self.current_balance *= (1 + pnl_pct)
        
        # Reset position
        self.position = 0
        self.entry_price = 0
        self.stop_loss = 0
        self.take_profit = 0
    
    async def run_backtest(self, hours: int = 12) -> Dict:
        """Run improved backtest."""
        print(f"\n{'='*60}")
        print(f"IMPROVED BACKTEST - {hours}H HISTORICAL DATA")
        print(f"{'='*60}")
        
        # Fetch data
        self.market_data = await self.fetch_historical_data(hours=hours + 2)
        
        if len(self.market_data) < 200:
            print("ERROR: Insufficient data")
            return {}
        
        # Take exactly requested hours
        target_bars = hours * 60
        if len(self.market_data) > target_bars:
            self.market_data = self.market_data[-target_bars:]
        
        start_time = datetime.fromtimestamp(self.market_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(self.market_data[-1]["timestamp"] / 1000)
        
        print(f"Period: {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%Y-%m-%d %H:%M')}")
        print(f"Bars: {len(self.market_data)}")
        print(f"Initial Balance: ${self.initial_balance:,.2f}")
        print(f"Signal Cooldown: {self.signal_cooldown_minutes} minutes")
        print(f"Min Movement: {self.min_move_threshold:.1%}")
        print(f"Stop Loss: {self.stop_loss_pct:.1%} | Take Profit: {self.take_profit_pct:.1%}")
        
        print(f"\n{'Bar':<6} | {'Time':<8} | {'Price':<10} | {'Signal':<6} | {'Position':<8} | {'Balance':<10} | {'Reason'}")
        print("-" * 95)
        
        signals_generated = 0
        trades_executed = 0
        
        # Main backtest loop
        for i in range(100, len(self.market_data)):
            current_bar = self.market_data[i]
            current_price = current_bar["close"]
            current_time = datetime.fromtimestamp(current_bar["timestamp"] / 1000)
            
            # Check stop conditions first
            stop_triggered = self.check_stop_conditions(current_price, current_bar["timestamp"])
            
            # Compute features
            features = self.compute_features_at_time(i)
            
            signal = None
            reason = ""
            
            if features and not stop_triggered:
                # Generate signal
                signal = self.generate_signal(features)
                
                if signal:
                    signals_generated += 1
                    
                    # Execute trade
                    if self.execute_trade(signal, current_price, current_bar["timestamp"]):
                        trades_executed += 1
                        reason = f"New {signal}"
            
            # Print updates every 30 minutes or when there's activity
            if i % 30 == 0 or signal or stop_triggered:
                position_str = f"{self.position:+.1f}" if self.position != 0 else "Flat"
                time_str = current_time.strftime('%H:%M')
                signal_str = signal[:4].upper() if signal else ("STOP" if stop_triggered else "---")
                
                if not reason and stop_triggered:
                    reason = self.trades[-1]["reason"] if self.trades else "stop"
                
                print(f"{i:<6} | {time_str:<8} | ${current_price:<9.2f} | {signal_str:<6} | "
                      f"{position_str:<8} | ${self.current_balance:<9.2f} | {reason}")
        
        # Close final position
        if self.position != 0:
            final_price = self.market_data[-1]["close"]
            self._close_position(final_price, self.market_data[-1]["timestamp"], "final_close")
        
        # Generate results
        return self._generate_results(start_time, end_time, hours, signals_generated, trades_executed)
    
    def _generate_results(self, start_time: datetime, end_time: datetime, 
                         hours: float, signals: int, executed: int) -> Dict:
        """Generate comprehensive results."""
        
        if not self.trades:
            return {
                "error": "No trades executed",
                "signals_generated": signals,
                "trades_executed": executed
            }
        
        # Trade analysis
        winning_trades = [t for t in self.trades if t["pnl_pct"] > 0]
        losing_trades = [t for t in self.trades if t["pnl_pct"] < 0]
        
        win_rate = len(winning_trades) / len(self.trades)
        avg_win = np.mean([t["pnl_pct"] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([abs(t["pnl_pct"]) for t in losing_trades]) if losing_trades else 0
        
        # Performance metrics
        returns = np.array([t["pnl_pct"] for t in self.trades])
        total_return = ((self.current_balance - self.initial_balance) / self.initial_balance) * 100
        
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365 * 24 * 60)
        else:
            sharpe = 0
        
        # Max drawdown
        cumulative = np.cumsum(returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdowns = running_max - cumulative
        max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0
        
        # Trade distribution by reason
        reasons = {}
        for trade in self.trades:
            reason = trade.get("reason", "unknown")
            reasons[reason] = reasons.get(reason, 0) + 1
        
        return {
            "summary": {
                "start_time": start_time.strftime('%Y-%m-%d %H:%M:%S'),
                "end_time": end_time.strftime('%Y-%m-%d %H:%M:%S'),
                "duration_hours": hours,
                "total_bars": len(self.market_data),
                "signals_generated": signals,
                "trades_executed": executed,
                "total_return_pct": total_return,
                "sharpe_ratio": sharpe,
                "max_drawdown_pct": max_drawdown * 100,
                "win_rate": win_rate,
                "total_trades": len(self.trades),
                "avg_win_pct": avg_win * 100,
                "avg_loss_pct": avg_loss * 100,
                "profit_factor": (avg_win * len(winning_trades)) / (avg_loss * len(losing_trades)) if losing_trades else float('inf'),
                "trade_reasons": reasons
            },
            "trades": self.trades[-10:],  # Last 10 trades
            "parameters": self.current_params
        }


def print_improved_results(results: Dict):
    """Print improved backtest results."""
    if "error" in results:
        print(f"\nERROR: {results['error']}")
        return
    
    summary = results["summary"]
    
    print(f"\n{'='*60}")
    print(f"IMPROVED BACKTEST RESULTS")
    print(f"{'='*60}")
    
    print(f"\nPERFORMANCE:")
    print(f"   Total Return: {summary['total_return_pct']:+.2f}%")
    print(f"   Sharpe Ratio: {summary['sharpe_ratio']:.2f}")
    print(f"   Max Drawdown: {summary['max_drawdown_pct']:.2f}%")
    print(f"   Win Rate: {summary['win_rate']:.1%}")
    print(f"   Profit Factor: {summary['profit_factor']:.2f}")
    
    print(f"\nTRADING ACTIVITY:")
    print(f"   Signals Generated: {summary['signals_generated']}")
    print(f"   Trades Executed: {summary['trades_executed']}")
    print(f"   Signal-to-Trade Ratio: {summary['trades_executed']/max(1,summary['signals_generated']):.1%}")
    print(f"   Avg Win: +{summary['avg_win_pct']:.2f}%")
    print(f"   Avg Loss: -{summary['avg_loss_pct']:.2f}%")
    
    print(f"\nTRADE REASONS:")
    for reason, count in summary["trade_reasons"].items():
        print(f"   {reason}: {count} trades")
    
    if results["trades"]:
        print(f"\nLAST 10 TRADES:")
        print(f"   {'Time':<8} | {'Side':<5} | {'Entry':<9} | {'Exit':<9} | {'PnL%':<7} | {'Reason'}")
        print("   " + "-"*65)
        
        for trade in results["trades"]:
            entry_time = datetime.fromtimestamp(trade["entry_time"] / 1000).strftime('%H:%M')
            side = trade["side"][:4].upper()
            pnl_pct = trade["pnl_pct"] * 100
            reason = trade.get("reason", "")[:10]
            
            print(f"   {entry_time:<8} | {side:<5} | ${trade['entry_price']:<8.2f} | "
                  f"${trade['exit_price']:<8.2f} | {pnl_pct:+6.2f}% | {reason}")


async def main():
    """Run improved backtest."""
    print("BTC Agent - Improved Backtesting Engine")
    print("Enhanced Signal Filtering & Risk Management")
    print("=" * 60)
    
    backtester = ImprovedBacktester(initial_balance=10000.0)
    
    try:
        # Run 12-hour backtest
        results = await backtester.run_backtest(hours=12)
        
        if results:
            print_improved_results(results)
            
            # Save results
            with open("improved_backtest_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
                
            print(f"\nResults saved to: improved_backtest_results.json")
        
    except KeyboardInterrupt:
        print("\nBacktest interrupted by user")
    except Exception as e:
        print(f"\nBacktest failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())