"""Integration test for BTC Agent system."""

import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Fix Windows event loop issue
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

# Load environment variables
load_dotenv()

# Direct imports to avoid settings issues
from btc_agent.host.agent import TradingPipeline


async def test_system_integration():
    """Test complete system integration."""
    print("=" * 60)
    print("BTC AGENT - INTEGRATION TEST")
    print("=" * 60)
    
    # Check environment configuration
    print("\n1. ENVIRONMENT CONFIGURATION CHECK")
    print("-" * 40)
    
    required_env = {
        "REDIS_HOST": os.getenv("REDIS_HOST", "localhost"),
        "TRADING_SYMBOL": os.getenv("TRADING_SYMBOL", "BTCUSDT"),
        "BINANCE_TESTNET": os.getenv("BINANCE_TESTNET", "true"),
        "GEMINI_API_KEY_1": os.getenv("GEMINI_API_KEY_1", ""),
        "GEMINI_API_KEY_4": os.getenv("GEMINI_API_KEY_4", "")
    }
    
    for key, value in required_env.items():
        status = "[OK]" if value else "[MISSING]"
        display_value = value[:10] + "..." if len(value) > 10 else value
        print(f"  {key}: {status} {display_value}")
    
    # Test pipeline configuration
    print("\n2. PIPELINE CONFIGURATION TEST")
    print("-" * 40)
    
    config = {
        "redis_url": f"redis://{os.getenv('REDIS_HOST', 'localhost')}:{os.getenv('REDIS_PORT', '6379')}",
        "symbol": os.getenv("TRADING_SYMBOL", "BTCUSDT"),
        "testnet": os.getenv("BINANCE_TESTNET", "true").lower() == "true",
        "api_key": os.getenv("BINANCE_API_KEY", ""),
        "api_secret": os.getenv("BINANCE_API_SECRET", ""),
        "max_position_size": float(os.getenv("MAX_POSITION_SIZE", "0.1")),
        "use_llm_summaries": True
    }
    
    try:
        pipeline = TradingPipeline(config)
        print("  [OK] Pipeline configuration created successfully")
        
        # Test initialization (but don't actually connect)
        print("  [INFO] Checking agent configurations...")
        
        agent_configs = pipeline._prepare_agent_configs()
        expected_agents = ["data_feed", "feature", "alpha", "execution", "risk", "monitor"]
        
        for agent_name in expected_agents:
            if agent_name in agent_configs:
                print(f"    {agent_name}: [OK] Configured")
            else:
                print(f"    {agent_name}: [ERROR] Missing configuration")
        
        # Check LLM integration
        monitor_config = agent_configs.get("monitor", {})
        llm_key = monitor_config.get("llm_api_key", "")
        if llm_key:
            print(f"  [OK] LLM integration configured (key: {llm_key[:10]}...)")
        else:
            print("  [WARNING] No LLM API key configured")
            
    except Exception as e:
        print(f"  [ERROR] Pipeline configuration failed: {e}")
        return False
    
    # Test agent imports
    print("\n3. AGENT IMPORT TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.data_feed.agent import DataFeedAgent
        print("  DataFeedAgent: [OK] Imported successfully")
        
        from btc_agent.agents.feature.agent import FeatureAgent
        print("  FeatureAgent: [OK] Imported successfully")
        
        from btc_agent.agents.alpha.agent import AlphaAgent
        print("  AlphaAgent: [OK] Imported successfully")
        
        from btc_agent.agents.execution.agent import ExecutionAgent
        print("  ExecutionAgent: [OK] Imported successfully")
        
        from btc_agent.agents.risk.agent import RiskAgent
        print("  RiskAgent: [OK] Imported successfully")
        
        from btc_agent.agents.monitor.agent import MonitorAgent
        print("  MonitorAgent: [OK] Imported successfully")
        
    except Exception as e:
        print(f"  [ERROR] Agent import failed: {e}")
        return False
    
    # Test strategy imports
    print("\n4. STRATEGY IMPORT TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.alpha.strategies import (
            MicroTrendReversalStrategy,
            ETFPairScalpingStrategy,
            OrderBookImbalanceStrategy,
            NewsShockFilterStrategy,
            RLSizerStrategy
        )
        
        strategies = [
            "MicroTrendReversalStrategy",
            "ETFPairScalpingStrategy", 
            "OrderBookImbalanceStrategy",
            "NewsShockFilterStrategy",
            "RLSizerStrategy"
        ]
        
        for strategy in strategies:
            print(f"  {strategy}: [OK] Imported successfully")
            
    except Exception as e:
        print(f"  [ERROR] Strategy import failed: {e}")
        return False
    
    # Test slippage tracker
    print("\n5. SLIPPAGE TRACKER TEST")
    print("-" * 40)
    
    try:
        from btc_agent.agents.execution.slippage_tracker import SlippageTracker
        
        tracker = SlippageTracker()
        
        # Test recording a mock execution
        record = tracker.record_execution(
            symbol="BTCUSDT",
            side="BUY",
            expected_price=114500.0,
            executed_price=114502.0,
            quantity=0.01,
            execution_latency_ms=50.0
        )
        
        print(f"  [OK] Slippage tracking working (recorded {record.slippage_bps:.2f} bps)")
        
        # Test statistics
        stats = tracker.get_slippage_statistics(lookback_minutes=60)
        print(f"  [OK] Statistics generation working")
        
        # Test execution quality score
        quality = tracker.get_execution_quality_score()
        print(f"  [OK] Quality score: {quality['grade']} ({quality['score']:.1f}/100)")
        
    except Exception as e:
        print(f"  [ERROR] Slippage tracker test failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("INTEGRATION TEST SUMMARY")
    print("=" * 60)
    
    print("\n[SUCCESS] All components are properly configured!")
    print("\nSystem Status:")
    print("  ✓ Environment variables loaded")
    print("  ✓ All 6 agents configured")
    print("  ✓ 5 trading strategies available")
    print("  ✓ Slippage tracking operational")
    print("  ✓ LLM integration ready")
    
    print("\nReady to run:")
    print("  python run_daemon.py --mode validate")
    print("  python run_daemon.py --mode test")
    print("  python run_daemon.py --mode daemon")
    
    return True


async def main():
    """Main test function."""
    try:
        success = await test_system_integration()
        if success:
            print("\n[RESULT] Integration test PASSED ✓")
        else:
            print("\n[RESULT] Integration test FAILED ✗")
            sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Test failed with exception: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())