"""Standalone test without internal imports."""
import asyncio
import time
import json
import requests
from datetime import datetime
from typing import Dict, List, Optional, Tuple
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


class SimpleFeatureEngine:
    """Simplified feature engine."""
    
    def __init__(self):
        self.kline_data = []
        
    def update(self, klines: List[Dict]):
        """Update with new kline data."""
        for kline in klines:
            self.kline_data.append(kline)
        
        # Keep last 1000 bars
        if len(self.kline_data) > 1000:
            self.kline_data = self.kline_data[-1000:]
            
    def compute_features(self) -> Optional[Dict]:
        """Compute technical features."""
        if len(self.kline_data) < 50:
            return None
            
        start_time = time.perf_counter()
        
        # Convert to numpy arrays
        closes = np.array([k["c"] for k in self.kline_data])
        volumes = np.array([k["v"] for k in self.kline_data])
        
        # Compute indicators
        ema_9 = fast_ema(closes, 9)
        ema_21 = fast_ema(closes, 21)
        ema_50 = fast_ema(closes, 50)
        rsi = fast_rsi(closes, 14)
        
        # Volume ratio
        vol_avg = np.mean(volumes[-20:]) if len(volumes) > 20 else np.mean(volumes)
        volume_ratio = volumes[-1] / vol_avg if vol_avg > 0 else 1.0
        
        computation_time = (time.perf_counter() - start_time) * 1000
        
        return {
            "current_price": closes[-1],
            "ema_9": ema_9[-1],
            "ema_21": ema_21[-1],
            "ema_50": ema_50[-1],
            "rsi_14": rsi[-1],
            "volume_ratio": volume_ratio,
            "computation_time_ms": computation_time
        }


class SimpleVirtualTrader:
    """Simple virtual trader."""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.initial_balance = initial_balance
        self.balance = initial_balance
        self.position = 0.0  # Current BTC position
        self.entry_price = 0.0
        self.trades = []
        self.current_price = 0.0
        
    def execute_trade(self, side: str, quantity: float, price: float):
        """Execute a virtual trade."""
        if side == "BUY":
            cost = quantity * price * 1.0004  # Include 0.04% fee
            if cost <= self.balance:
                self.balance -= cost
                self.position += quantity
                if self.position > 0:
                    self.entry_price = price
                    
        elif side == "SELL":
            if quantity <= self.position:
                proceeds = quantity * price * 0.9996  # Subtract 0.04% fee
                self.balance += proceeds
                
                # Calculate PnL
                if self.position > 0:
                    pnl = (price - self.entry_price) * quantity
                    self.trades.append({
                        "side": side,
                        "quantity": quantity,
                        "price": price,
                        "pnl": pnl,
                        "timestamp": int(time.time() * 1000)
                    })
                    
                self.position -= quantity
                if self.position <= 0:
                    self.entry_price = 0.0
                    
    def update_price(self, price: float):
        """Update current price."""
        self.current_price = price
        
    def get_portfolio_value(self) -> float:
        """Get current portfolio value."""
        return self.balance + (self.position * self.current_price)
        
    def get_stats(self) -> Dict:
        """Get trading statistics."""
        portfolio_value = self.get_portfolio_value()
        
        if not self.trades:
            return {
                "total_trades": 0, 
                "total_pnl": 0, 
                "win_rate": 0,
                "portfolio_value": portfolio_value,
                "roi_percent": ((portfolio_value - self.initial_balance) / self.initial_balance) * 100
            }
            
        total_pnl = sum(trade["pnl"] for trade in self.trades)
        winning_trades = sum(1 for trade in self.trades if trade["pnl"] > 0)
        
        return {
            "total_trades": len(self.trades),
            "total_pnl": total_pnl,
            "win_rate": winning_trades / len(self.trades),
            "portfolio_value": portfolio_value,
            "roi_percent": ((portfolio_value - self.initial_balance) / self.initial_balance) * 100
        }


def simple_signal_generator(features: Dict) -> Optional[Dict]:
    """Generate trading signals."""
    ema_9 = features.get("ema_9")
    ema_21 = features.get("ema_21")
    rsi = features.get("rsi_14")
    volume_ratio = features.get("volume_ratio", 1.0)
    
    if not all([ema_9, ema_21, rsi]):
        return None
        
    # Long signal
    if ema_9 > ema_21 and rsi < 70 and volume_ratio > 1.2:
        return {
            "type": "long",
            "confidence": min(0.8, 0.5 + (volume_ratio - 1.0) * 0.3),
            "reason": f"EMA cross up, RSI={rsi:.1f}, Vol={volume_ratio:.2f}"
        }
        
    # Short signal  
    if ema_9 < ema_21 and rsi > 30 and volume_ratio > 1.2:
        return {
            "type": "short", 
            "confidence": min(0.8, 0.5 + (volume_ratio - 1.0) * 0.3),
            "reason": f"EMA cross down, RSI={rsi:.1f}, Vol={volume_ratio:.2f}"
        }
        
    return None


async def fetch_binance_data(limit: int = 200) -> List[Dict]:
    """Fetch recent data from Binance."""
    url = "https://fapi.binance.com/fapi/v1/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": "1m", 
        "limit": limit
    }
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        
        klines = response.json()
        
        formatted_data = []
        for kline in klines:
            formatted_data.append({
                "t": int(kline[6]),  # Close time
                "o": float(kline[1]),
                "h": float(kline[2]),  
                "l": float(kline[3]),
                "c": float(kline[4]),
                "v": float(kline[5])
            })
            
        return formatted_data
        
    except Exception as e:
        print(f"ERROR: Error fetching data: {e}")
        return []


async def run_trading_test():
    """Run the standalone trading test."""
    print("BTC Agent - Standalone Trading Test")
    print("=" * 50)
    
    # Initialize components
    feature_engine = SimpleFeatureEngine()
    virtual_trader = SimpleVirtualTrader(initial_balance=10000.0)
    
    # Fetch data
    print("Fetching market data...")
    market_data = await fetch_binance_data(limit=200)
    
    if not market_data:
        print("ERROR: No market data available")
        return
        
    print(f"SUCCESS: Fetched {len(market_data)} bars")
    
    # Initialize with historical data
    init_data = market_data[:-60]  # Use most for initialization
    test_data = market_data[-60:]  # Test with last 60 bars
    
    feature_engine.update(init_data)
    
    print(f"Testing with {len(test_data)} bars")
    print(f"\n{'Bar':<4} | {'Price':<10} | {'Signal':<6} | {'Action':<15} | {'Portfolio':<10} | {'ROI':<8}")
    print("-" * 75)
    
    signals_generated = 0
    trades_executed = 0
    
    # Process test data bar by bar
    for i, bar in enumerate(test_data):
        current_price = bar["c"]
        virtual_trader.update_price(current_price)
        
        # Update features
        feature_engine.update([bar])
        features = feature_engine.compute_features()
        
        if features:
            # Generate signal
            signal = simple_signal_generator(features)
            
            if signal and signal["confidence"] >= 0.6:
                signals_generated += 1
                
                # Execute trade
                if signal["type"] == "long" and virtual_trader.position <= 0:
                    virtual_trader.execute_trade("BUY", 0.1, current_price)
                    trades_executed += 1
                    action = "BUY 0.1"
                    
                elif signal["type"] == "short" and virtual_trader.position > 0:
                    virtual_trader.execute_trade("SELL", virtual_trader.position, current_price) 
                    trades_executed += 1
                    action = f"SELL {virtual_trader.position:.3f}"
                    
                else:
                    action = f"HOLD ({signal['type']})"
                    
                signal_str = signal["type"][:4].upper()
                
            else:
                action = "No Signal"
                signal_str = "---"
                
            stats = virtual_trader.get_stats()
            portfolio_value = stats["portfolio_value"]
            roi = stats["roi_percent"]
            
            if i % 5 == 0 or signal:  # Print every 5th bar or when there's a signal
                print(f"{i+1:<4} | ${current_price:<9.2f} | {signal_str:<6} | {action:<15} | "
                      f"${portfolio_value:<9.2f} | {roi:<+7.2f}%")
                      
        await asyncio.sleep(0.001)  # Tiny delay
        
    # Final results
    final_stats = virtual_trader.get_stats()
    
    print(f"\n" + "="*50)
    print("STANDALONE TEST COMPLETE")
    print("="*50)
    
    print(f"\nRESULTS:")
    print(f"   Initial Balance:     ${virtual_trader.initial_balance:>10,.2f}")
    print(f"   Final Portfolio:     ${final_stats['portfolio_value']:>10,.2f}")
    print(f"   Total PnL:           ${final_stats['total_pnl']:>+10,.2f}")
    print(f"   ROI:                 {final_stats['roi_percent']:>+10.2f}%")
    
    print(f"\nPERFORMANCE:")
    print(f"   Signals Generated:   {signals_generated:>10,}")
    print(f"   Trades Executed:     {trades_executed:>10,}")
    print(f"   Total Trades:        {final_stats['total_trades']:>10,}")
    print(f"   Win Rate:            {final_stats['win_rate']:>10.1%}")
    
    # Feature computation test
    if features:
        comp_time = features.get("computation_time_ms", 0)
        print(f"   Feature Calc Time:   {comp_time:>9.2f}ms")
        
    print(f"\nSYSTEM CHECK:")
    
    if signals_generated > 0:
        print("   [OK] Signal generation working")
    else:
        print("   [WARN] No signals generated")
        
    if trades_executed > 0:
        print("   [OK] Trade execution working")  
    else:
        print("   [WARN] No trades executed")
        
    if features and features.get("computation_time_ms", 0) < 5:
        print("   [OK] Fast feature computation (<5ms)")
    else:
        print("   [WARN] Slow feature computation")
        
    # Save results
    results = {
        "timestamp": datetime.now().isoformat(),
        "final_stats": final_stats,
        "system_performance": {
            "signals_generated": signals_generated,
            "trades_executed": trades_executed,
            "feature_computation_ms": features.get("computation_time_ms", 0) if features else 0
        }
    }
    
    with open("standalone_test_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nResults saved to: standalone_test_results.json")
    
    # Final assessment
    if final_stats["roi_percent"] > 0:
        print(f"\n[PASS] TEST PASSED - Profitable trading system!")
    elif trades_executed > 0:
        print(f"\n[PARTIAL] TEST PARTIAL - System trades but needs optimization") 
    else:
        print(f"\n[FAIL] TEST NEEDS WORK - No trading activity")


if __name__ == "__main__":
    asyncio.run(run_trading_test())