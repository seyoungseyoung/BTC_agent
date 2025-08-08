"""Fixed backtesting engine with proper logic."""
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


class FixedBacktester:
    def __init__(self):
        self.balance = 10000.0
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0
        self.trades = []
        self.market_data = []
        
        # Risk management
        self.stop_loss_pct = 0.004  # 0.4%
        self.take_profit_pct = 0.008  # 0.8%
        self.max_hold_minutes = 30
        
    async def fetch_data(self, hours: int = 12):
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        
        response = requests.get(url, params=params)
        klines = response.json()
        
        return [{
            "timestamp": int(k[0]),
            "close": float(k[4]),
            "volume": float(k[5])
        } for k in klines]
    
    def get_indicators(self, current_index: int):
        if current_index < 30:
            return None
            
        data = self.market_data[:current_index + 1]
        closes = np.array([d["close"] for d in data])
        volumes = np.array([d["volume"] for d in data])
        
        ema_9 = fast_ema(closes, 9)[-1]
        ema_21 = fast_ema(closes, 21)[-1] 
        rsi = fast_rsi(closes, 14)[-1]
        vol_avg = fast_ema(volumes, 20)[-1]
        vol_ratio = volumes[-1] / vol_avg if vol_avg > 0 else 1.0
        
        return {
            "ema_9": ema_9,
            "ema_21": ema_21,
            "rsi": rsi,
            "vol_ratio": vol_ratio,
            "close": closes[-1]
        }
    
    def generate_signal(self, indicators):
        if not indicators:
            return None
        
        ema_9 = indicators["ema_9"]
        ema_21 = indicators["ema_21"] 
        rsi = indicators["rsi"]
        vol_ratio = indicators["vol_ratio"]
        
        # More realistic conditions
        if ema_9 > ema_21 and rsi < 50 and vol_ratio > 1.1:  # Uptrend + not overbought + volume
            return "long"
        elif ema_9 < ema_21 and rsi > 50 and vol_ratio > 1.1:  # Downtrend + not oversold + volume
            return "short"
        
        return None
    
    def should_close(self, current_price: float, current_time: int):
        if self.position == 0:
            return False
            
        # Time limit
        minutes_held = (current_time - self.entry_time) / (60 * 1000)
        if minutes_held > self.max_hold_minutes:
            return "timeout"
        
        # Stop loss / Take profit
        if self.position > 0:  # Long
            pnl_pct = (current_price - self.entry_price) / self.entry_price
            if pnl_pct <= -self.stop_loss_pct:
                return "stop_loss"
            elif pnl_pct >= self.take_profit_pct:
                return "take_profit"
        else:  # Short
            pnl_pct = (self.entry_price - current_price) / self.entry_price
            if pnl_pct <= -self.stop_loss_pct:
                return "stop_loss"
            elif pnl_pct >= self.take_profit_pct:
                return "take_profit"
        return False
    
    def execute_trade(self, action: str, price: float, timestamp: int):
        if action in ["long", "short"]:
            # Close existing position if opposite
            if (action == "long" and self.position < 0) or (action == "short" and self.position > 0):
                self.close_position(price, timestamp, "reverse")
            
            # Open new position if flat
            if self.position == 0:
                self.position = 1.0 if action == "long" else -1.0
                self.entry_price = price
                self.entry_time = timestamp
                return True
        
        elif action:  # Close reason
            self.close_position(price, timestamp, action)
            return True
            
        return False
    
    def close_position(self, price: float, timestamp: int, reason: str):
        if self.position == 0:
            return
            
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - price) / self.entry_price
        
        pnl_pct -= 0.0006  # Fees
        
        self.trades.append({
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": price,
            "pnl_pct": pnl_pct,
            "reason": reason
        })
        
        self.balance *= (1 + pnl_pct)
        self.position = 0
        self.entry_price = 0
        self.entry_time = 0
    
    async def run_backtest(self):
        print("Fixed Backtest Engine - Proper Risk Management")
        print("=" * 60)
        
        # Fetch data
        self.market_data = await self.fetch_data(12)
        print(f"Fetched {len(self.market_data)} bars")
        
        start_time = datetime.fromtimestamp(self.market_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(self.market_data[-1]["timestamp"] / 1000)
        print(f"Period: {start_time.strftime('%H:%M')} to {end_time.strftime('%H:%M')}")
        
        signals = 0
        executions = 0
        
        for i in range(30, len(self.market_data)):
            bar = self.market_data[i]
            price = bar["close"]
            timestamp = bar["timestamp"]
            
            # Check if should close position
            close_reason = self.should_close(price, timestamp)
            if close_reason:
                self.execute_trade(close_reason, price, timestamp)
                executions += 1
                continue
            
            # Generate signal
            indicators = self.get_indicators(i)
            signal = self.generate_signal(indicators)
            
            if signal:
                signals += 1
                if self.execute_trade(signal, price, timestamp):
                    executions += 1
        
        # Close final position
        if self.position != 0:
            final_bar = self.market_data[-1]
            self.close_position(final_bar["close"], final_bar["timestamp"], "final")
        
        # Results
        total_return = ((self.balance - 10000) / 10000) * 100
        
        print(f"\nRESULTS:")
        print(f"  Signals Generated: {signals}")
        print(f"  Trade Executions: {executions}")
        print(f"  Completed Trades: {len(self.trades)}")
        print(f"  Final Balance: ${self.balance:.2f}")
        print(f"  Total Return: {total_return:+.2f}%")
        
        if self.trades:
            wins = [t for t in self.trades if t["pnl_pct"] > 0]
            win_rate = len(wins) / len(self.trades)
            avg_win = np.mean([t["pnl_pct"] for t in wins]) * 100 if wins else 0
            avg_loss = np.mean([abs(t["pnl_pct"]) for t in self.trades if t["pnl_pct"] < 0]) * 100
            
            print(f"  Win Rate: {win_rate:.1%}")
            print(f"  Avg Win: +{avg_win:.2f}%")
            print(f"  Avg Loss: -{avg_loss:.2f}%")
            
            # Last 5 trades
            print(f"\nLAST 5 TRADES:")
            for trade in self.trades[-5:]:
                entry_time = datetime.fromtimestamp(trade["entry_time"] / 1000).strftime('%H:%M')
                pnl = trade["pnl_pct"] * 100
                print(f"  {entry_time}: {trade['side'].upper()} -> {pnl:+.2f}% ({trade['reason']})")


async def main():
    backtester = FixedBacktester()
    await backtester.run_backtest()


if __name__ == "__main__":
    asyncio.run(main())