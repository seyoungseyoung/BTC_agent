"""Test script for virtual trading functionality."""
import asyncio
import logging
import time
from datetime import datetime, timedelta

import redis.asyncio as redis
import requests

from src.btc_agent.data.feature_engine import FeatureEngine
from src.btc_agent.execution.virtual_trader import VirtualTradingEngine
from src.btc_agent.strategy.parameter_tuner_agent import ParameterTunerAgent
from src.btc_agent.strategy.meta_bandit_agent import MetaBanditAgent


class VirtualTradingTest:
    """Test virtual trading with real market data."""
    
    def __init__(self):
        self.virtual_trader = VirtualTradingEngine(initial_balance=10000.0)
        self.feature_engine = FeatureEngine(max_history=1000)
        self.parameter_tuner = ParameterTunerAgent()
        self.meta_bandit = MetaBanditAgent()
        
        # Redis for simulation data
        self.redis_client = None
        
        # Test state
        self.current_prices = {"BTCUSDT": 0.0}
        self.test_duration_minutes = 60  # Test for 1 hour of simulated trading
        self.bars_processed = 0
        
    async def initialize(self):
        """Initialize test environment."""
        self.redis_client = redis.from_url("redis://localhost:6379")
        await self.parameter_tuner.initialize()
        await self.meta_bandit.initialize()
        
        print("🚀 Virtual Trading Test Initialized")
        print(f"Initial Balance: ${self.virtual_trader.portfolio.initial_balance:,.2f}")
        
    async def fetch_historical_data(self, hours: int = 24) -> list:
        """Fetch recent historical kline data from Binance."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)  # X hours ago
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        
        try:
            response = requests.get(url, params=params)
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
                
            print(f"📊 Fetched {len(formatted_klines)} historical 1-minute bars")
            return formatted_klines[-720:] if len(formatted_klines) > 720 else formatted_klines  # Last 12 hours
            
        except Exception as e:
            print(f"❌ Error fetching historical data: {e}")
            return []
            
    async def simulate_trading_session(self):
        """Simulate a trading session with historical data."""
        print("\n" + "="*60)
        print("🎯 STARTING VIRTUAL TRADING SIMULATION")
        print("="*60)
        
        # Fetch historical data
        historical_data = await self.fetch_historical_data(hours=12)
        
        if not historical_data:
            print("❌ No historical data available")
            return
            
        # Initialize with some historical data for feature computation
        initial_data = historical_data[:-100]  # Use all but last 100 bars for initialization
        test_data = historical_data[-100:]     # Use last 100 bars for testing
        
        # Load initial data
        self.feature_engine.update_klines(initial_data)
        self.parameter_tuner.update_kline_data(initial_data)
        
        print(f"📈 Loaded {len(initial_data)} bars for initialization")
        print(f"🧪 Testing with {len(test_data)} bars")
        
        # Run initial parameter optimization
        print("\n🔧 Running initial parameter optimization...")
        parameters = await self.parameter_tuner.optimize_parameters()
        
        if parameters:
            self.meta_bandit.update_parameter_sets(parameters)
            print(f"✅ Initialized with {len(parameters)} parameter sets")
            for i, param in enumerate(parameters):
                print(f"   #{i+1}: EMA({param.ema_short},{param.ema_long}) "
                      f"RSI({param.rsi_period},{param.rsi_oversold:.1f},{param.rsi_overbought:.1f}) "
                      f"Score={param.score:.4f}")
        else:
            print("⚠️  No initial parameters generated, using defaults")
            
        # Simulate bar-by-bar trading
        print(f"\n📊 Starting bar-by-bar simulation...")
        
        for i, bar in enumerate(test_data):
            await self._process_bar(bar, i + 1, len(test_data))
            
            # Brief pause to simulate real-time processing
            await asyncio.sleep(0.01)
            
        # Final results
        await self._print_final_results()
        
    async def _process_bar(self, bar: dict, bar_num: int, total_bars: int):
        """Process a single bar of market data."""
        self.bars_processed += 1
        current_price = bar["c"]
        self.current_prices["BTCUSDT"] = current_price
        
        # Update feature engine
        self.feature_engine.update_klines([bar])
        
        # Update positions with current price
        self.virtual_trader.update_positions(self.current_prices)
        
        # Compute features
        features = self.feature_engine.compute_features()
        
        if not features or "error" in features:
            return
            
        # Generate ensemble signal
        ensemble_signal = await self.meta_bandit.generate_ensemble_signal(features)
        
        if ensemble_signal and ensemble_signal.confidence >= 0.5:
            # Execute virtual trade
            try:
                side = "BUY" if ensemble_signal.signal_type == "long" else "SELL"
                quantity = 0.1  # Fixed quantity for testing
                
                virtual_order = self.virtual_trader.execute_market_order(
                    symbol="BTCUSDT",
                    side=side,
                    quantity=quantity,
                    current_price=current_price
                )
                
                # Get contributing params summary
                param_summary = ", ".join([f"{p[0][:8]}" for p in ensemble_signal.contributing_params[:2]])
                
                print(f"Bar {bar_num:3d}/{total_bars} | Price: ${current_price:8.2f} | "
                      f"{ensemble_signal.signal_type.upper():5s} | "
                      f"Conf: {ensemble_signal.confidence:.3f} | "
                      f"Params: {param_summary}")
                      
            except Exception as e:
                print(f"❌ Trade execution error: {e}")
                
        # Periodic updates
        if bar_num % 20 == 0:
            await self._print_progress_update(bar_num, total_bars)
            
        # Re-optimize parameters every 30 bars (simulate 30-minute cycle)
        if bar_num % 30 == 0 and bar_num < total_bars - 10:
            await self._reoptimize_parameters()
            
    async def _reoptimize_parameters(self):
        """Re-optimize parameters during simulation."""
        print(f"\n🔄 Re-optimizing parameters...")
        
        # Update parameter tuner with recent data
        recent_history = self.feature_engine._kline_df.tail(720).to_dicts() if self.feature_engine._kline_df is not None else []
        if recent_history:
            formatted_recent = []
            for row in recent_history:
                formatted_recent.append({
                    "t": row["timestamp"],
                    "o": row["open"],
                    "h": row["high"],
                    "l": row["low"],
                    "c": row["close"],
                    "v": row["volume"]
                })
            
            self.parameter_tuner.update_kline_data(formatted_recent)
            
            new_parameters = await self.parameter_tuner.optimize_parameters()
            if new_parameters:
                self.meta_bandit.update_parameter_sets(new_parameters)
                print(f"   ✅ Updated with {len(new_parameters)} new parameter sets")
            else:
                print("   ⚠️  Re-optimization yielded no results")
                
    async def _print_progress_update(self, bar_num: int, total_bars: int):
        """Print progress update."""
        portfolio_summary = self.virtual_trader.get_portfolio_summary()
        positions = self.virtual_trader.get_position_details()
        
        print(f"\n📊 Progress Update (Bar {bar_num}/{total_bars})")
        print(f"   Portfolio Value: ${portfolio_summary['portfolio_value']:,.2f}")
        print(f"   Total PnL: ${portfolio_summary['total_pnl']:+,.2f}")
        print(f"   ROI: {portfolio_summary['roi_percent']:+.2f}%")
        print(f"   Active Positions: {len(positions)}")
        print(f"   Total Trades: {portfolio_summary['total_trades']}")
        
        if portfolio_summary['total_trades'] > 0:
            stats = portfolio_summary['statistics']
            print(f"   Win Rate: {stats['win_rate']:.1%}")
            print(f"   Avg Win: ${stats['avg_win']:.2f} | Avg Loss: ${stats['avg_loss']:.2f}")
            
    async def _print_final_results(self):
        """Print final simulation results."""
        portfolio_summary = self.virtual_trader.get_portfolio_summary()
        positions = self.virtual_trader.get_position_details()
        stats = portfolio_summary['statistics']
        
        print(f"\n" + "="*60)
        print("🎉 VIRTUAL TRADING SIMULATION COMPLETE")
        print("="*60)
        
        print(f"\n💰 PORTFOLIO SUMMARY:")
        print(f"   Initial Balance:     ${portfolio_summary['initial_balance']:>10,.2f}")
        print(f"   Final Portfolio:     ${portfolio_summary['portfolio_value']:>10,.2f}")
        print(f"   Total PnL:           ${portfolio_summary['total_pnl']:>+10,.2f}")
        print(f"   Unrealized PnL:      ${portfolio_summary['unrealized_pnl']:>+10,.2f}")
        print(f"   ROI:                 {portfolio_summary['roi_percent']:>+10.2f}%")
        
        print(f"\n📊 TRADING STATISTICS:")
        print(f"   Total Trades:        {stats['total_trades']:>10,}")
        print(f"   Winning Trades:      {stats['winning_trades']:>10,}")
        print(f"   Losing Trades:       {stats['losing_trades']:>10,}")
        print(f"   Win Rate:            {stats['win_rate']:>10.1%}")
        print(f"   Average Win:         ${stats['avg_win']:>10.2f}")
        print(f"   Average Loss:        ${stats['avg_loss']:>10.2f}")
        print(f"   Max Drawdown:        {stats['max_drawdown']:>10.1%}")
        print(f"   Sharpe Ratio:        {stats['sharpe_ratio']:>10.2f}")
        
        if positions:
            print(f"\n🔒 OPEN POSITIONS:")
            for pos in positions:
                print(f"   {pos['side']:5s} {pos['size']:8.4f} @ ${pos['entry_price']:8.2f} | "
                      f"Current: ${pos['current_price']:8.2f} | "
                      f"PnL: ${pos['unrealized_pnl']:+8.2f} | "
                      f"Duration: {pos['duration_minutes']:.1f}min")
        else:
            print(f"\n🔒 No open positions")
            
        # Save results
        self.virtual_trader.save_results("virtual_trading_results.json")
        print(f"\n💾 Results saved to: virtual_trading_results.json")
        
        # Performance assessment
        if portfolio_summary['roi_percent'] > 0:
            print(f"\n✅ SIMULATION SUCCESSFUL - Positive ROI achieved!")
        else:
            print(f"\n⚠️  SIMULATION SHOWED LOSS - Strategy needs refinement")
            
        if stats['total_trades'] > 0:
            print(f"📈 Trading System Active - {stats['total_trades']} trades executed")
        else:
            print(f"🚫 No trades executed - Check signal generation logic")
            
    async def cleanup(self):
        """Cleanup test resources."""
        if self.redis_client:
            await self.redis_client.close()
        await self.parameter_tuner.close()
        await self.meta_bandit.close()


async def main():
    """Main test function."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Suppress some verbose logs
    logging.getLogger('websockets').setLevel(logging.WARNING)
    logging.getLogger('aiohttp').setLevel(logging.WARNING)
    
    print("🤖 BTC Agent - Virtual Trading Test")
    print("=" * 50)
    
    test = VirtualTradingTest()
    
    try:
        await test.initialize()
        await test.simulate_trading_session()
        
    except KeyboardInterrupt:
        print("\n❌ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await test.cleanup()
        print("\n👋 Virtual trading test completed")


if __name__ == "__main__":
    asyncio.run(main())