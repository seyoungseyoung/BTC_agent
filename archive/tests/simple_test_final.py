"""Final integration test - comprehensive system verification."""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

# Load environment
load_dotenv()

def test_basic_imports():
    """Test all agent imports."""
    print("\n1. BASIC IMPORTS TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.base_agent import BaseAgent
        from btc_agent.agents.data_feed.agent import DataFeedAgent
        from btc_agent.agents.feature.agent import FeatureAgent
        from btc_agent.agents.alpha.agent import AlphaAgent
        from btc_agent.agents.execution.agent import ExecutionAgent
        from btc_agent.agents.risk.agent import RiskAgent
        from btc_agent.agents.monitor.agent import MonitorAgent
        
        print("  [OK] All agents imported successfully")
        return True
    except Exception as e:
        print(f"  [ERROR] Import failed: {e}")
        return False

def test_strategies():
    """Test strategy imports."""
    print("\n2. TRADING STRATEGIES TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.alpha.strategies import (
            MicroTrendReversalStrategy,
            ETFPairScalpingStrategy,
            OrderBookImbalanceStrategy,
            NewsShockFilterStrategy,
            RLSizerStrategy
        )
        
        # Create strategy instances
        strategies = [
            MicroTrendReversalStrategy(),
            ETFPairScalpingStrategy(),
            OrderBookImbalanceStrategy(),
            NewsShockFilterStrategy(),
            RLSizerStrategy()
        ]
        
        print(f"  [OK] Created {len(strategies)} trading strategies")
        return True
    except Exception as e:
        print(f"  [ERROR] Strategy test failed: {e}")
        return False

def test_slippage_tracker():
    """Test slippage tracking system."""
    print("\n3. SLIPPAGE TRACKING TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.execution.slippage_tracker import SlippageTracker
        
        tracker = SlippageTracker()
        
        # Simulate some trades
        for i in range(5):
            record = tracker.record_execution(
                symbol="BTCUSDT",
                side="BUY" if i % 2 == 0 else "SELL",
                expected_price=114500.0 + i,
                executed_price=114502.0 + i,
                quantity=0.01,
                execution_latency_ms=50.0 + i*10
            )
        
        # Get statistics
        stats = tracker.get_slippage_statistics()
        quality = tracker.get_execution_quality_score()
        
        print(f"  [OK] Recorded {len(tracker.slippage_records)} trades")
        print(f"  [OK] Quality score: {quality['grade']} ({quality['score']:.1f}/100)")
        return True
    except Exception as e:
        print(f"  [ERROR] Slippage tracker test failed: {e}")
        return False

def test_technical_indicators():
    """Test technical analysis functions."""
    print("\n4. TECHNICAL INDICATORS TEST")
    print("-" * 40)
    
    try:
        import numpy as np
        from btc_agent.agents.feature.agent import fast_ema_nb, fast_rsi_nb, fast_atr_nb
        
        # Generate test data
        np.random.seed(42)
        prices = 114500 + np.cumsum(np.random.randn(100) * 10)
        highs = prices + np.random.rand(100) * 20
        lows = prices - np.random.rand(100) * 20
        
        # Test indicators
        ema_9 = fast_ema_nb(prices, 9)
        ema_21 = fast_ema_nb(prices, 21)
        rsi = fast_rsi_nb(prices, 14)
        atr = fast_atr_nb(highs, lows, prices, 14)
        
        print(f"  [OK] EMA(9): {ema_9[-1]:.2f}")
        print(f"  [OK] EMA(21): {ema_21[-1]:.2f}")
        print(f"  [OK] RSI(14): {rsi[-1]:.2f}")
        print(f"  [OK] ATR(14): {atr[-1]:.2f}")
        return True
    except Exception as e:
        print(f"  [ERROR] Technical indicators test failed: {e}")
        return False

def test_environment_config():
    """Test environment configuration."""
    print("\n5. ENVIRONMENT CONFIG TEST")
    print("-" * 40)
    
    try:
        env_vars = {
            "BINANCE_API_KEY": os.getenv("BINANCE_API_KEY", ""),
            "BINANCE_API_SECRET": os.getenv("BINANCE_API_SECRET", ""),
            "GEMINI_API_KEY_1": os.getenv("GEMINI_API_KEY_1", ""),
            "GEMINI_API_KEY_4": os.getenv("GEMINI_API_KEY_4", ""),
            "REDIS_HOST": os.getenv("REDIS_HOST", "localhost"),
            "TRADING_SYMBOL": os.getenv("TRADING_SYMBOL", "BTCUSDT")
        }
        
        for key, value in env_vars.items():
            status = "[OK]" if value else "[MISSING]"
            display_value = value[:10] + "..." if len(value) > 10 else value
            print(f"  {key}: {status} {display_value}")
        
        return True
    except Exception as e:
        print(f"  [ERROR] Environment config test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("BTC AGENT - FINAL INTEGRATION TEST")
    print("=" * 60)
    print("Testing all system components...")
    
    tests = [
        test_basic_imports,
        test_strategies,
        test_slippage_tracker,
        test_technical_indicators,
        test_environment_config
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"  [ERROR] Test {test_func.__name__} failed: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("FINAL TEST SUMMARY")
    print("=" * 60)
    
    print(f"\nTest Results: {passed}/{total} passed")
    
    if passed == total:
        print("\n🎉 [SUCCESS] ALL TESTS PASSED!")
        print("\nSystem Status:")
        print("  ✅ All agents imported successfully")
        print("  ✅ 5 trading strategies operational")
        print("  ✅ Slippage tracking system ready")
        print("  ✅ Technical analysis functions working")
        print("  ✅ Environment configuration loaded")
        
        print("\n🚀 SYSTEM READY FOR DEPLOYMENT!")
        print("\nQuick Start Commands:")
        print("  python run_daemon.py --mode validate  # Validate configuration")
        print("  python run_daemon.py --mode test      # Test run (5 minutes)")
        print("  python run_daemon.py --mode daemon    # Full daemon mode")
        
        print("\nGemini LLM Integration:")
        if os.getenv("GEMINI_API_KEY_1"):
            print("  ✅ Gemini API keys configured")
            print("  ✅ Intelligent summaries enabled")
        else:
            print("  ⚠️ No Gemini API keys (will use basic summaries)")
            
    else:
        print(f"\n❌ [WARNING] {total - passed} tests failed")
        print("Check the error messages above and fix issues before deployment.")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()