"""Command line interface for the BTC trading agent."""
import asyncio
import logging
import signal
import sys

import click

from ..btc_trading_engine import BTCTradingEngine
from .settings import AppSettings


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )


@click.group()
def cli():
    """BTC 1-minute trading agent CLI."""
    pass


@cli.command()
@click.option("--config", default=".env", help="Configuration file path")
@click.option("--log-level", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)")
def run(config: str, log_level: str):
    """Run the BTC trading engine."""
    setup_logging(log_level)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting BTC Trading Agent...")
    
    # Load settings
    try:
        settings = AppSettings(_env_file=config)
        logger.info(f"Loaded configuration from {config}")
        logger.info(f"Trading mode: {'TESTNET' if settings.binance.testnet else 'MAINNET'}")
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        sys.exit(1)
        
    # Initialize trading engine
    engine = BTCTradingEngine(settings)
    
    # Setup graceful shutdown
    shutdown_event = asyncio.Event()
    
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        shutdown_event.set()
        
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    async def main():
        try:
            await engine.start()
            
            # Wait for shutdown signal
            await shutdown_event.wait()
            
        except Exception as e:
            logger.error(f"Engine error: {e}")
        finally:
            await engine.stop()
            
    # Run the engine
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Shutdown completed")
        
        
@cli.command()
@click.option("--config", default=".env", help="Configuration file path")
def validate_config(config: str):
    """Validate configuration file."""
    try:
        settings = AppSettings(_env_file=config)
        
        click.echo(f"✓ Configuration valid: {config}")
        click.echo(f"  Binance API Key: {'***' + settings.binance.api_key[-8:] if settings.binance.api_key else 'NOT SET'}")
        click.echo(f"  Testnet Mode: {settings.binance.testnet}")
        click.echo(f"  Redis URL: {settings.redis.url}")
        click.echo(f"  Trading Symbol: {settings.trading.symbol}")
        click.echo(f"  Max Position Size: {settings.trading.max_position_size:.1%}")
        
    except Exception as e:
        click.echo(f"✗ Configuration error: {e}")
        sys.exit(1)
        
        
@cli.command()
@click.option("--config", default=".env", help="Configuration file path")
async def test_connection(config: str):
    """Test connection to Binance API and Redis."""
    setup_logging("INFO")
    logger = logging.getLogger(__name__)
    
    try:
        settings = AppSettings(_env_file=config)
    except Exception as e:
        click.echo(f"Configuration error: {e}")
        sys.exit(1)
        
    # Test Redis connection
    try:
        import redis.asyncio as redis
        
        redis_client = redis.from_url(settings.redis.url)
        await redis_client.ping()
        await redis_client.close()
        
        click.echo("✓ Redis connection successful")
        
    except Exception as e:
        click.echo(f"✗ Redis connection failed: {e}")
        
    # Test Binance API connection
    try:
        from ..execution.execution_agent import ExecutionAgent
        
        execution_agent = ExecutionAgent(
            api_key=settings.binance.api_key,
            api_secret=settings.binance.api_secret,
            testnet=settings.binance.testnet
        )
        
        await execution_agent.start()
        positions = await execution_agent.get_positions()
        await execution_agent.stop()
        
        click.echo(f"✓ Binance API connection successful ({len(positions)} positions)")
        
    except Exception as e:
        click.echo(f"✗ Binance API connection failed: {e}")
        

if __name__ == "__main__":
    cli()