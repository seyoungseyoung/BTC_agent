"""BTC Agent - Daemon Mode Runner

This script runs the complete BTC trading agent system in daemon mode.
All agents run concurrently with inter-agent communication via Redis.
"""

import asyncio
import os
import sys
import signal
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

from btc_agent.host.agent import HostAgent, TradingPipeline


def load_configuration():
    """Load configuration from environment and .env file."""
    load_dotenv()
    
    config = {
        # Redis configuration
        "redis_url": os.getenv("REDIS_URL", "redis://localhost:6379"),
        
        # Exchange configuration
        "exchange": os.getenv("EXCHANGE", "binance"),
        "symbol": os.getenv("SYMBOL", "BTCUSDT"),
        "testnet": os.getenv("TESTNET", "true").lower() == "true",
        
        # API credentials
        "api_key": os.getenv("BINANCE_API_KEY", ""),
        "api_secret": os.getenv("BINANCE_SECRET_KEY", ""),
        
        # Notification settings
        "slack_webhook": os.getenv("SLACK_WEBHOOK", ""),
        "telegram_bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
        "telegram_chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
        
        # Risk parameters
        "max_position_size": float(os.getenv("MAX_POSITION_SIZE", "0.1")),
        "max_daily_loss": float(os.getenv("MAX_DAILY_LOSS", "0.05")),
        "max_drawdown": float(os.getenv("MAX_DRAWDOWN", "0.15")),
        "max_leverage": float(os.getenv("MAX_LEVERAGE", "3.0")),
        
        # Execution settings
        "max_slippage_bps": float(os.getenv("MAX_SLIPPAGE_BPS", "10")),
        "use_market_orders": os.getenv("USE_MARKET_ORDERS", "false").lower() == "true",
        
        # Alpha generation
        "min_confidence": float(os.getenv("MIN_CONFIDENCE", "0.6")),
        "ensemble_voting": os.getenv("ENSEMBLE_VOTING", "true").lower() == "true"
    }
    
    return config


async def run_trading_system(config: dict, mode: str = "daemon"):
    """Run the complete trading system."""
    
    print("\n" + "="*60)
    print("BTC AGENT - Multi-Agent Trading System")
    print("="*60)
    print(f"Mode: {mode.upper()}")
    print(f"Exchange: {config['exchange']}")
    print(f"Symbol: {config['symbol']}")
    print(f"Testnet: {config['testnet']}")
    print(f"Redis: {config['redis_url']}")
    print("="*60 + "\n")
    
    if mode == "daemon":
        # Run in daemon mode (continuous operation)
        pipeline = TradingPipeline(config)
        
        # Handle shutdown signals
        def signal_handler(signum, frame):
            print("\n[Runner] Shutdown signal received")
            asyncio.create_task(pipeline.stop())
            
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        try:
            await pipeline.run_forever()
        except Exception as e:
            print(f"[Runner] Fatal error: {e}")
            await pipeline.stop()
            
    elif mode == "test":
        # Run in test mode (limited duration)
        pipeline = TradingPipeline(config)
        
        try:
            await pipeline.initialize()
            await pipeline.start()
            
            print("[Test Mode] Running for 5 minutes...")
            await asyncio.sleep(300)  # Run for 5 minutes
            
            print("[Test Mode] Test completed")
            
        finally:
            await pipeline.stop()
            
    elif mode == "validate":
        # Validate configuration only
        pipeline = TradingPipeline(config)
        
        try:
            await pipeline.initialize()
            print("[Validation] Configuration is valid")
            print("[Validation] All agents initialized successfully")
            
            # Get initial status
            host = HostAgent(config)
            await host.start()
            status = await host.get_pipeline_status()
            
            print("\n[Validation] Pipeline Status:")
            print(f"  Agents: {status['pipeline']['agents_count']}")
            for agent_name, agent_status in status['agents'].items():
                print(f"  - {agent_name}: Ready")
                
            await host.stop()
            
        except Exception as e:
            print(f"[Validation] Configuration error: {e}")
            sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="BTC Agent - Multi-Agent Trading System")
    
    parser.add_argument(
        "--mode",
        choices=["daemon", "test", "validate"],
        default="daemon",
        help="Running mode (default: daemon)"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file (optional)"
    )
    
    parser.add_argument(
        "--testnet",
        action="store_true",
        help="Use testnet (overrides config)"
    )
    
    parser.add_argument(
        "--symbol",
        type=str,
        help="Trading symbol (overrides config)"
    )
    
    parser.add_argument(
        "--redis",
        type=str,
        help="Redis URL (overrides config)"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_configuration()
    
    # Override with command line arguments
    if args.testnet:
        config["testnet"] = True
    if args.symbol:
        config["symbol"] = args.symbol
    if args.redis:
        config["redis_url"] = args.redis
        
    # Print startup banner
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║     ██████╗ ████████╗ ██████╗     █████╗  ██████╗      ║
    ║     ██╔══██╗╚══██╔══╝██╔════╝    ██╔══██╗██╔════╝      ║
    ║     ██████╔╝   ██║   ██║         ███████║██║  ███╗     ║
    ║     ██╔══██╗   ██║   ██║         ██╔══██║██║   ██║     ║
    ║     ██████╔╝   ██║   ╚██████╗    ██║  ██║╚██████╔╝     ║
    ║     ╚═════╝    ╚═╝    ╚═════╝    ╚═╝  ╚═╝ ╚═════╝      ║
    ║                                                          ║
    ║          Multi-Agent Algorithmic Trading System         ║
    ║                    Version 1.0.0                        ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Run the system
    try:
        asyncio.run(run_trading_system(config, args.mode))
    except KeyboardInterrupt:
        print("\n[Runner] Shutdown completed")
    except Exception as e:
        print(f"\n[Runner] Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()