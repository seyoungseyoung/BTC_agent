"""Simplified test without external dependencies."""
import asyncio
import time
import json
import sys
import os
from datetime import datetime

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

try:
    import requests
except ImportError:
    print("❌ requests library not found. Install with: pip install requests")
    exit(1)

from src.btc_agent.data.feature_engine import FeatureEngine
from src.btc_agent.execution.virtual_trader import VirtualTradingEngine


class SimpleTradingTest:
    """Simplified trading test without Redis dependencies."""
    
    def __init__(self):
        self.virtual_trader = VirtualTradingEngine(initial_balance=10000.0)
        self.feature_engine = FeatureEngine(max_history=1000)
        self.current_prices = {"BTCUSDT": 0.0}
        self.signals_generated = 0
        self.trades_executed = 0
        
    def fetch_recent_data(self, limit: int = 100) -> list:
        """Fetch recent kline data from Binance."""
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
            
            # Convert to our format
            formatted_klines = []
            for kline in klines:
                formatted_klines.append({
                    "t": int(kline[6]),  # Close time
                    "o": float(kline[1]),  # Open
                    "h": float(kline[2]),  # High  
                    "l": float(kline[3]),  # Low
                    "c": float(kline[4]),  # Close
                    "v": float(kline[5])   # Volume
                })
                
            print(f"📊 Fetched {len(formatted_klines)} recent 1-minute bars")
            return formatted_klines
            
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            return []
    
    def simple_signal_generator(self, features: dict) -> dict:
        """Simple signal generation logic for testing."""
        if not features or "error" in features:
            return None
            
        # Simple EMA crossover strategy
        ema_9 = features.get("ema_9")
        ema_21 = features.get("ema_21")
        rsi_14 = features.get("rsi_14")
        volume_ratio = features.get("volume_ratio", 1.0)
        current_price = features.get("current_price")
        
        if not all([ema_9, ema_21, rsi_14, current_price]):
            return None
            
        signal_type = None
        confidence = 0.0
        reason = ""
        
        # EMA crossover signals
        if ema_9 > ema_21:
            if rsi_14 < 70 and volume_ratio > 1.2:
                signal_type = "long"
                confidence = 0.6 + min(0.3, (volume_ratio - 1.0) * 0.2)
                reason = f"EMA crossover long: {ema_9:.2f} > {ema_21:.2f}, RSI={rsi_14:.1f}, Vol={volume_ratio:.2f}"
                
        elif ema_9 < ema_21:
            if rsi_14 > 30 and volume_ratio > 1.2:
                signal_type = "short"
                confidence = 0.6 + min(0.3, (volume_ratio - 1.0) * 0.2)
                reason = f"EMA crossover short: {ema_9:.2f} < {ema_21:.2f}, RSI={rsi_14:.1f}, Vol={volume_ratio:.2f}"
                
        if signal_type and confidence >= 0.5:
            return {
                "signal_type": signal_type,
                "confidence": confidence,
                "price": current_price,
                "reason": reason
            }
            
        return None
        
    async def run_test(self):
        """Run the simplified trading test."""
        print("🎯 STARTING SIMPLIFIED TRADING TEST")
        print("=" * 50)
        
        # Fetch recent market data
        historical_data = self.fetch_recent_data(limit=200)
        
        if not historical_data:
            print("❌ No data available for testing")
            return
            
        # Initialize with historical data
        init_data = historical_data[:-50]  # Use most data for initialization
        test_data = historical_data[-50:]  # Use last 50 bars for testing
        
        print(f"📈 Initializing with {len(init_data)} bars")
        print(f"🧪 Testing with {len(test_data)} bars")
        
        # Load initial data
        self.feature_engine.update_klines(init_data)
        
        # Test bar-by-bar processing
        print(f"\n📊 Starting bar-by-bar simulation...")
        print(f"{'Bar':<4} | {'Price':<10} | {'Signal':<6} | {'Conf':<6} | {'Action':<15} | {'Portfolio':<10}")
        print("-" * 70)
        
        for i, bar in enumerate(test_data):
            current_price = bar["c"]
            self.current_prices["BTCUSDT"] = current_price
            
            # Update feature engine
            self.feature_engine.update_klines([bar])
            
            # Update positions
            self.virtual_trader.update_positions(self.current_prices)
            
            # Compute features
            features = self.feature_engine.compute_features()
            
            if features and "error" not in features:
                # Generate signal
                signal = self.simple_signal_generator(features)
                
                if signal:
                    self.signals_generated += 1
                    
                    # Execute virtual trade
                    try:
                        side = "BUY" if signal["signal_type"] == "long" else "SELL"
                        quantity = 0.05  # Small quantity for testing
                        
                        virtual_order = self.virtual_trader.execute_market_order(
                            symbol="BTCUSDT",
                            side=side,
                            quantity=quantity,
                            current_price=current_price
                        )
                        
                        self.trades_executed += 1
                        action = f"{side} {quantity}"
                        
                    except Exception as e:
                        action = f"ERROR: {str(e)[:10]}"
                        
                    # Get portfolio value
                    portfolio_summary = self.virtual_trader.get_portfolio_summary()
                    portfolio_value = portfolio_summary['portfolio_value']
                    
                    print(f"{i+1:<4} | ${current_price:<9.2f} | {signal['signal_type']:<6} | "
                          f"{signal['confidence']:<6.3f} | {action:<15} | ${portfolio_value:<9.2f}")
                          
                else:
                    if i % 10 == 0:  # Print every 10th bar if no signal
                        portfolio_summary = self.virtual_trader.get_portfolio_summary()
                        portfolio_value = portfolio_summary['portfolio_value']
                        print(f"{i+1:<4} | ${current_price:<9.2f} | {'---':<6} | {'---':<6} | "
                              f"{'No signal':<15} | ${portfolio_value:<9.2f}")
            
            # Small delay to simulate real processing
            await asyncio.sleep(0.01)
            
        # Print final results
        await self._print_results()
        
    async def _print_results(self):
        """Print final test results."""
        portfolio_summary = self.virtual_trader.get_portfolio_summary()
        positions = self.virtual_trader.get_position_details()
        stats = portfolio_summary['statistics']
        
        print(f"\n" + "="*50)
        print("🎉 SIMPLIFIED TRADING TEST COMPLETE")
        print("="*50)
        
        print(f"\n💰 PORTFOLIO RESULTS:")
        print(f"   Initial Balance:     ${portfolio_summary['initial_balance']:>10,.2f}")
        print(f"   Final Portfolio:     ${portfolio_summary['portfolio_value']:>10,.2f}")
        print(f"   Total PnL:           ${portfolio_summary['total_pnl']:>+10,.2f}")
        print(f"   ROI:                 {portfolio_summary['roi_percent']:>+10.2f}%")
        
        print(f"\n📊 SYSTEM PERFORMANCE:")
        print(f"   Signals Generated:   {self.signals_generated:>10,}")
        print(f"   Trades Executed:     {self.trades_executed:>10,}")
        print(f"   Signal->Trade Rate:  {(self.trades_executed/max(1,self.signals_generated)*100):>9.1f}%")
        
        if stats['total_trades'] > 0:
            print(f"\n🎯 TRADING STATISTICS:")
            print(f"   Total Trades:        {stats['total_trades']:>10,}")
            print(f"   Win Rate:            {stats['win_rate']:>10.1%}")
            print(f"   Average Win:         ${stats['avg_win']:>10.2f}")
            print(f"   Average Loss:        ${stats['avg_loss']:>10.2f}")
            print(f"   Max Drawdown:        {stats['max_drawdown']:>10.1%}")
            
        if positions:
            print(f"\n🔒 OPEN POSITIONS:")
            for pos in positions:
                print(f"   {pos['side']:5s} {pos['size']:8.4f} @ ${pos['entry_price']:8.2f} | "
                      f"PnL: ${pos['unrealized_pnl']:+8.2f}")
                      
        # System health assessment
        print(f"\n🔧 SYSTEM ASSESSMENT:")
        
        feature_computation = self.feature_engine.compute_features()
        if feature_computation:
            comp_time = feature_computation.get("computation_time_ms", 0)
            print(f"   ✅ Feature computation: {comp_time:.2f}ms")
        else:
            print(f"   ❌ Feature computation failed")
            
        if self.signals_generated > 0:
            print(f"   ✅ Signal generation working")
        else:
            print(f"   ⚠️  No signals generated")
            
        if self.trades_executed > 0:
            print(f"   ✅ Trade execution working")
        else:
            print(f"   ⚠️  No trades executed")
            
        # Save simple results
        results = {
            "timestamp": datetime.now().isoformat(),
            "portfolio": portfolio_summary,
            "system_performance": {
                "signals_generated": self.signals_generated,
                "trades_executed": self.trades_executed,
                "signal_to_trade_rate": self.trades_executed/max(1,self.signals_generated)
            }
        }
        
        with open("simple_test_results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
            
        print(f"\n💾 Results saved to: simple_test_results.json")
        
        # Final verdict
        if portfolio_summary['roi_percent'] > 0:
            print(f"\n✅ TEST PASSED - System generates profitable signals!")
        elif self.trades_executed > 0:
            print(f"\n⚠️  TEST MIXED - System trades but needs optimization")
        else:
            print(f"\n❌ TEST NEEDS WORK - System not generating trades")


async def main():
    """Main test function."""
    print("🤖 BTC Agent - Simplified Trading Test")
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)
    
    test = SimpleTradingTest()
    
    try:
        await test.run_test()
        
    except KeyboardInterrupt:
        print("\n❌ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n👋 Test completed")


if __name__ == "__main__":
    asyncio.run(main())