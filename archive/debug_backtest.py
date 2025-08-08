"""Debug version to understand what's happening in the backtest."""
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


class DebugBacktester:
    """Debug version with detailed logging."""
    
    def __init__(self):
        self.market_data = []
        self.position = 0.0
        self.entry_price = 0.0
        self.balance = 10000.0
        self.trades = []
        self.debug_log = []
        
        # Simple parameters
        self.ema_short = 9
        self.ema_long = 21
        self.rsi_period = 14
        self.volume_threshold = 1.2
        
    async def fetch_data(self, hours: int = 2) -> List[Dict]:
        """Fetch recent data for debugging."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 200
        }
        
        response = requests.get(url, params=params)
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
        
        return data
    
    def compute_indicators(self, current_index: int) -> Dict:
        """Compute indicators for current bar."""
        if current_index < 50:
            return {}
            
        # Use data up to current index only (no future data)
        lookback = self.market_data[:current_index + 1]
        
        if len(lookback) < 30:
            return {}
        
        closes = np.array([d["close"] for d in lookback])
        volumes = np.array([d["volume"] for d in lookback])
        
        # Calculate indicators
        ema_short_values = fast_ema(closes, self.ema_short)
        ema_long_values = fast_ema(closes, self.ema_long)
        rsi_values = fast_rsi(closes, self.rsi_period)
        
        # Volume analysis
        vol_ma = fast_ema(volumes, 20)
        
        current_bar = lookback[-1]
        
        features = {
            "timestamp": current_bar["timestamp"],
            "close": current_bar["close"],
            "volume": current_bar["volume"],
            "ema_short": ema_short_values[-1],
            "ema_long": ema_long_values[-1],
            "rsi": rsi_values[-1],
            "volume_ratio": volumes[-1] / vol_ma[-1] if vol_ma[-1] > 0 else 1.0,
        }
        
        # Add crossover information
        if len(ema_short_values) >= 2 and len(ema_long_values) >= 2:
            features["ema_cross_up"] = (
                ema_short_values[-1] > ema_long_values[-1] and 
                ema_short_values[-2] <= ema_long_values[-2]
            )
            features["ema_cross_down"] = (
                ema_short_values[-1] < ema_long_values[-1] and 
                ema_short_values[-2] >= ema_long_values[-2]
            )
        else:
            features["ema_cross_up"] = False
            features["ema_cross_down"] = False
        
        return features
    
    def generate_signal(self, features: Dict) -> Optional[str]:
        """Generate trading signal with debug info."""
        if not features:
            self.debug_log.append("No features available")
            return None
        
        close = features["close"]
        ema_short = features["ema_short"]
        ema_long = features["ema_long"]
        rsi = features["rsi"]
        vol_ratio = features["volume_ratio"]
        ema_cross_up = features.get("ema_cross_up", False)
        ema_cross_down = features.get("ema_cross_down", False)
        
        debug_info = {
            "time": datetime.fromtimestamp(features["timestamp"] / 1000).strftime('%H:%M'),
            "price": close,
            "ema_short": ema_short,
            "ema_long": ema_long,
            "rsi": rsi,
            "vol_ratio": vol_ratio,
            "ema_cross_up": ema_cross_up,
            "ema_cross_down": ema_cross_down
        }
        
        # Long signal conditions
        if ema_cross_up and rsi < 70 and vol_ratio > self.volume_threshold:
            debug_info["signal"] = "LONG"
            debug_info["reason"] = f"EMA cross up, RSI {rsi:.1f}, Vol {vol_ratio:.1f}x"
            self.debug_log.append(debug_info)
            return "long"
        
        # Short signal conditions  
        elif ema_cross_down and rsi > 30 and vol_ratio > self.volume_threshold:
            debug_info["signal"] = "SHORT"
            debug_info["reason"] = f"EMA cross down, RSI {rsi:.1f}, Vol {vol_ratio:.1f}x"
            self.debug_log.append(debug_info)
            return "short"
        
        # RSI extreme conditions
        elif rsi < 30 and vol_ratio > self.volume_threshold:
            debug_info["signal"] = "LONG (RSI)"
            debug_info["reason"] = f"RSI oversold {rsi:.1f}, Vol {vol_ratio:.1f}x"
            self.debug_log.append(debug_info)
            return "long"
            
        elif rsi > 70 and vol_ratio > self.volume_threshold:
            debug_info["signal"] = "SHORT (RSI)"
            debug_info["reason"] = f"RSI overbought {rsi:.1f}, Vol {vol_ratio:.1f}x"
            self.debug_log.append(debug_info)
            return "short"
        
        # Log why no signal was generated (sample every 10th bar to avoid spam)
        if len(self.debug_log) % 10 == 0:
            debug_info["signal"] = "NONE"
            debug_info["reason"] = self._get_no_signal_reason(features)
            self.debug_log.append(debug_info)
        
        return None
    
    def _get_no_signal_reason(self, features: Dict) -> str:
        """Analyze why no signal was generated."""
        reasons = []
        
        rsi = features["rsi"]
        vol_ratio = features["volume_ratio"]
        ema_short = features["ema_short"]
        ema_long = features["ema_long"]
        
        if vol_ratio <= self.volume_threshold:
            reasons.append(f"Low volume ({vol_ratio:.1f}x < {self.volume_threshold}x)")
        
        if 30 <= rsi <= 70:
            reasons.append(f"Neutral RSI ({rsi:.1f})")
        
        if abs(ema_short - ema_long) / ema_short < 0.001:  # Less than 0.1% difference
            reasons.append("EMAs too close")
        
        return ", ".join(reasons) if reasons else "No clear conditions met"
    
    def execute_trade(self, signal: str, price: float, timestamp: int) -> bool:
        """Execute trade."""
        executed = False
        
        if signal == "long" and self.position <= 0:
            if self.position < 0:
                self._close_position(price, timestamp)
            self.position = 1.0
            self.entry_price = price
            executed = True
            
        elif signal == "short" and self.position >= 0:
            if self.position > 0:
                self._close_position(price, timestamp)
            self.position = -1.0
            self.entry_price = price
            executed = True
        
        return executed
    
    def _close_position(self, exit_price: float, timestamp: int):
        """Close position and record trade."""
        if self.position == 0:
            return
        
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (exit_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - exit_price) / self.entry_price
        
        # Apply fees
        pnl_pct -= 0.0006
        
        self.trades.append({
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "timestamp": timestamp
        })
        
        # Update balance
        self.balance *= (1 + pnl_pct)
        
        self.position = 0
        self.entry_price = 0
    
    async def run_debug_backtest(self):
        """Run debug backtest."""
        print("=== DEBUG BACKTEST ===")
        
        # Fetch 2 hours of data
        self.market_data = await self.fetch_data(hours=2)
        print(f"Fetched {len(self.market_data)} bars")
        
        start_time = datetime.fromtimestamp(self.market_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(self.market_data[-1]["timestamp"] / 1000)
        print(f"Period: {start_time.strftime('%H:%M')} to {end_time.strftime('%H:%M')}")
        
        print(f"\nParameters:")
        print(f"  EMA: {self.ema_short}/{self.ema_long}")
        print(f"  RSI: {self.rsi_period}")
        print(f"  Volume threshold: {self.volume_threshold}x")
        
        # Process each bar
        signals_generated = 0
        trades_executed = 0
        
        for i in range(50, len(self.market_data)):
            current_bar = self.market_data[i]
            
            # Compute indicators (using only past data)
            features = self.compute_indicators(i)
            
            if features:
                # Generate signal
                signal = self.generate_signal(features)
                
                if signal:
                    signals_generated += 1
                    
                    # Execute trade
                    if self.execute_trade(signal, current_bar["close"], current_bar["timestamp"]):
                        trades_executed += 1
        
        # Close final position
        if self.position != 0:
            final_price = self.market_data[-1]["close"]
            self._close_position(final_price, self.market_data[-1]["timestamp"])
        
        # Results
        print(f"\n=== RESULTS ===")
        print(f"Signals generated: {signals_generated}")
        print(f"Trades executed: {trades_executed}")
        print(f"Total trades completed: {len(self.trades)}")
        print(f"Final balance: ${self.balance:.2f}")
        print(f"Total return: {((self.balance - 10000) / 10000) * 100:+.2f}%")
        
        # Show last 10 debug entries with signals
        signal_logs = [log for log in self.debug_log if log.get("signal", "NONE") != "NONE"]
        
        print(f"\n=== SIGNAL ANALYSIS (Last 10) ===")
        for log in signal_logs[-10:]:
            print(f"{log['time']}: {log['signal']} @ ${log['price']:.2f} - {log['reason']}")
        
        # Show sample of "no signal" reasons
        no_signal_logs = [log for log in self.debug_log if log.get("signal", "NONE") == "NONE"]
        print(f"\n=== WHY NO SIGNALS? (Sample 5) ===")
        for log in no_signal_logs[-5:]:
            print(f"{log['time']}: {log['reason']}")
        
        return {
            "signals_generated": signals_generated,
            "trades_executed": trades_executed,
            "final_balance": self.balance,
            "total_return_pct": ((self.balance - 10000) / 10000) * 100,
            "trades": self.trades,
            "debug_log": self.debug_log[-20:]  # Last 20 entries
        }


async def main():
    """Run debug backtest."""
    backtester = DebugBacktester()
    results = await backtester.run_debug_backtest()
    
    # Save debug results
    with open("debug_backtest_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nDebug results saved to: debug_backtest_results.json")


if __name__ == "__main__":
    asyncio.run(main())