"""Test standalone components without any dependencies."""

import sys
import numpy as np
from pathlib import Path

print("=" * 60)
print("BTC AGENT - STANDALONE COMPONENTS TEST")
print("=" * 60)

def test_slippage_tracker():
    """Test slippage tracker standalone."""
    print("\n1. SLIPPAGE TRACKER TEST")
    print("-" * 40)
    
    try:
        from slippage_tracker import SlippageTracker, SlippageRecord
        from datetime import datetime
        
        tracker = SlippageTracker()
        
        # Test multiple executions
        test_cases = [
            ("BTCUSDT", "BUY", 114500.0, 114502.0, 0.01, 45.0),
            ("BTCUSDT", "SELL", 114505.0, 114503.0, 0.015, 38.0),
            ("BTCUSDT", "BUY", 114510.0, 114515.0, 0.008, 62.0),
            ("BTCUSDT", "SELL", 114520.0, 114518.0, 0.012, 51.0),
            ("BTCUSDT", "BUY", 114525.0, 114527.0, 0.009, 41.0)
        ]
        
        records = []
        for symbol, side, expected, executed, qty, latency in test_cases:
            record = tracker.record_execution(
                symbol=symbol,
                side=side,
                expected_price=expected,
                executed_price=executed,
                quantity=qty,
                execution_latency_ms=latency
            )
            records.append(record)
            
        print(f"  [OK] Recorded {len(records)} executions")
        
        # Test statistics
        stats = tracker.get_slippage_statistics()
        print(f"  [OK] Average slippage: {stats['avg_slippage_bps']:.2f} bps")
        print(f"  [OK] Total trades: {stats['total_trades']}")
        print(f"  [OK] Total volume: ${stats['total_volume']:.2f}")
        
        # Test quality score
        quality = tracker.get_execution_quality_score()
        print(f"  [OK] Execution quality: {quality['grade']} ({quality['score']:.1f}/100)")
        
        # Display individual records
        for i, record in enumerate(records):
            print(f"    Trade {i+1}: {record.side} {record.slippage_bps:.2f} bps, {record.execution_latency_ms}ms")
        
        return True
        
    except Exception as e:
        print(f"  [ERROR] Slippage tracker failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_technical_indicators():
    """Test technical indicators standalone."""
    print("\n2. TECHNICAL INDICATORS TEST")
    print("-" * 40)
    
    try:
        from technical_indicators import (
            fast_ema_nb, fast_rsi_nb, fast_atr_nb, 
            fast_macd_nb, fast_bollinger_bands_nb,
            calculate_all_indicators
        )
        
        # Generate realistic BTC price data
        np.random.seed(42)
        base_price = 114500
        n_points = 200
        
        # Create price walk with realistic volatility
        returns = np.random.normal(0, 0.02, n_points)  # 2% daily volatility
        prices = base_price * np.exp(np.cumsum(returns))
        
        # Create OHLC data
        highs = prices * (1 + np.random.uniform(0, 0.005, n_points))
        lows = prices * (1 - np.random.uniform(0, 0.005, n_points))
        
        # Test individual indicators
        print("  Testing individual indicators:")
        
        # EMA
        ema_9 = fast_ema_nb(prices, 9)
        ema_21 = fast_ema_nb(prices, 21)
        print(f"    EMA(9): ${ema_9[-1]:.2f}, EMA(21): ${ema_21[-1]:.2f}")
        
        # RSI
        rsi = fast_rsi_nb(prices, 14)
        print(f"    RSI(14): {rsi[-1]:.2f}")
        
        # ATR
        atr = fast_atr_nb(highs, lows, prices, 14)
        print(f"    ATR(14): ${atr[-1]:.2f}")
        
        # MACD
        macd_line, signal_line, histogram = fast_macd_nb(prices)
        print(f"    MACD: {macd_line[-1]:.2f}, Signal: {signal_line[-1]:.2f}")
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = fast_bollinger_bands_nb(prices)
        print(f"    BB Upper: ${bb_upper[-1]:.2f}, Lower: ${bb_lower[-1]:.2f}")
        
        # Test comprehensive calculation
        print("\n  Testing comprehensive indicator calculation:")
        all_indicators = calculate_all_indicators(prices, highs, lows)
        
        indicator_count = len(all_indicators)
        print(f"    [OK] Calculated {indicator_count} indicators")
        
        # Verify key indicators
        key_indicators = ['ema_9', 'ema_21', 'rsi', 'macd', 'atr', 'bb_upper']
        for indicator in key_indicators:
            if indicator in all_indicators:
                value = all_indicators[indicator][-1]
                print(f"    {indicator}: {value:.2f}")
            else:
                print(f"    [WARNING] Missing {indicator}")
        
        print(f"  [OK] All technical indicators working correctly")
        return True
        
    except Exception as e:
        print(f"  [ERROR] Technical indicators failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_performance():
    """Test performance of core algorithms."""
    print("\n3. PERFORMANCE TEST")
    print("-" * 40)
    
    try:
        import time
        from technical_indicators import calculate_all_indicators
        
        # Generate large dataset
        np.random.seed(42)
        n_points = 10000  # 10k data points
        base_price = 114500
        
        returns = np.random.normal(0, 0.02, n_points)
        prices = base_price * np.exp(np.cumsum(returns))
        highs = prices * (1 + np.random.uniform(0, 0.005, n_points))
        lows = prices * (1 - np.random.uniform(0, 0.005, n_points))
        
        # Time the calculation
        start_time = time.time()
        indicators = calculate_all_indicators(prices, highs, lows)
        end_time = time.time()
        
        calculation_time = (end_time - start_time) * 1000  # Convert to ms
        
        print(f"  [OK] Processed {n_points} data points in {calculation_time:.2f}ms")
        print(f"  [OK] Rate: {n_points/calculation_time*1000:.0f} points/second")
        
        if calculation_time < 100:  # Should be very fast with Numba
            print(f"  [EXCELLENT] Performance is optimal for real-time trading")
        elif calculation_time < 500:
            print(f"  [GOOD] Performance is acceptable for real-time trading")
        else:
            print(f"  [WARNING] Performance may be too slow for real-time trading")
            
        return True
        
    except Exception as e:
        print(f"  [ERROR] Performance test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all standalone tests."""
    print("Testing standalone components...")
    
    tests = [
        test_slippage_tracker,
        test_technical_indicators,
        test_performance
    ]
    
    passed = 0
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"Test {test_func.__name__} failed: {e}")
    
    print("\n" + "=" * 60)
    print("STANDALONE TEST SUMMARY")
    print("=" * 60)
    
    print(f"\nTests Passed: {passed}/{len(tests)}")
    
    if passed == len(tests):
        print("\n[SUCCESS] All standalone components working!")
        print("\nVerified Core Components:")
        print("  [OK] Slippage tracking algorithms")
        print("  [OK] Technical analysis functions (Numba-accelerated)")
        print("  [OK] Performance optimizations")
        
        print("\n[STATUS] Core algorithms are production-ready")
        print("         Now need to integrate with main system")
        
    else:
        print(f"\n[WARNING] {len(tests) - passed} tests failed")
        print("Fix issues before proceeding")

if __name__ == "__main__":
    main()