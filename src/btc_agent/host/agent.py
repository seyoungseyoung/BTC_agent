"""Host Agent - Main orchestrator for multi-agent trading pipeline."""

import asyncio
import json
import time
import os
from typing import Dict, Any, Optional, List
from datetime import datetime
import redis.asyncio as redis
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from ..agents.base_agent import BaseAgent
from ..agents.data_feed.agent import DataFeedAgent
from ..agents.feature.agent import FeatureAgent
from ..agents.alpha.agent import AlphaAgent
from ..agents.execution.agent import ExecutionAgent
from ..agents.risk.agent import RiskAgent
from ..agents.monitor.agent import MonitorAgent
from ..agents.macro.agent import MacroDataAgent


class TradingPipeline:
    """Sequential trading pipeline with parallel agent execution."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.agents = {}
        self.redis_client = None
        self.is_running = False
        
        # Gemini API keys for different agents (load from env)
        self.gemini_keys = [
            os.getenv("GEMINI_API_KEY_1", ""),
            os.getenv("GEMINI_API_KEY_2", ""),
            os.getenv("GEMINI_API_KEY_3", ""),
            os.getenv("GEMINI_API_KEY_4", "")
        ]
        
    async def initialize(self) -> None:
        """Initialize all agents in the pipeline."""
        try:
            # Setup Redis connection
            redis_url = self.config.get("redis_url", "redis://localhost:6379")
            self.redis_client = redis.from_url(redis_url)
            await self.redis_client.ping()
            print("[TradingPipeline] Redis connection established")
            
            # Initialize agents with configurations
            agent_configs = self._prepare_agent_configs()
            
            # Create agent instances
            self.agents = {
                "data_feed": DataFeedAgent(agent_configs["data_feed"]),
                "macro": MacroDataAgent(agent_configs["macro"]),
                "feature": FeatureAgent(agent_configs["feature"]),
                "alpha": AlphaAgent(agent_configs["alpha"]),
                "execution": ExecutionAgent(agent_configs["execution"]),
                "risk": RiskAgent(agent_configs["risk"]),
                "monitor": MonitorAgent(agent_configs["monitor"])
            }
            
            print(f"[TradingPipeline] Initialized {len(self.agents)} agents")
            
        except Exception as e:
            print(f"[TradingPipeline] Initialization error: {e}")
            raise
            
    def _prepare_agent_configs(self) -> Dict[str, Dict[str, Any]]:
        """Prepare individual agent configurations."""
        base_config = {
            "redis_url": self.config.get("redis_url", "redis://localhost:6379"),
            "testnet": self.config.get("testnet", True)
        }
        
        return {
            "data_feed": {
                **base_config,
                "symbol": self.config.get("symbol", "BTCUSDT"),
                "exchange": self.config.get("exchange", "binance"),
                "streams": ["kline_1m", "aggTrade", "depth20", "markPrice"]
            },
            "macro": {
                **base_config,
                "update_interval_seconds": 180,  # 3분마다 업데이트
                "symbols_monitored": ["DXY", "VIX", "Gold", "Treasury", "S&P500", "NASDAQ"]
            },
            "feature": {
                **base_config,
                "buffer_size": 1000,
                "update_interval_ms": 100,
                "ema_periods": [9, 21, 50, 200]
            },
            "alpha": {
                **base_config,
                "min_confidence": 0.6,
                "max_signals_per_minute": 5,
                "ensemble_voting": True,
                "micro_trend": {"convergence_threshold": 0.0005},
                "etf_pair": {"spread_threshold": 0.0005},
                "orderbook": {"imbalance_threshold": 0.3},
                "news_shock": {"vol_spike_threshold": 2.0},
                "rl_sizer": {"base_size": 0.02}
            },
            "execution": {
                **base_config,
                "max_slippage_bps": 10,
                "max_latency_ms": 100,
                "use_market_orders": False,
                "smart_routing": True,
                "api_key": self.config.get("api_key", ""),
                "api_secret": self.config.get("api_secret", "")
            },
            "risk": {
                **base_config,
                "max_position_size": 0.1,
                "max_daily_loss": 0.05,
                "max_drawdown": 0.15,
                "max_leverage": 3.0,
                "volatility_adjustment": True
            },
            "monitor": {
                **base_config,
                "slack_webhook": self.config.get("slack_webhook", ""),
                "telegram_bot_token": self.config.get("telegram_bot_token", ""),
                "telegram_chat_id": self.config.get("telegram_chat_id", ""),
                "use_llm_summaries": True,
                "llm_api_key": self.gemini_keys[3],  # Use 4th key for monitoring
                "llm_model": "gemini-1.5-flash-latest",
                "summary_interval": 60
            }
        }
        
    async def start(self) -> None:
        """Start all agents in the pipeline."""
        self.is_running = True
        print("[TradingPipeline] Starting all agents...")
        
        # Start agents in dependency order
        start_order = ["data_feed", "macro", "feature", "risk", "alpha", "execution", "monitor"]
        
        for agent_name in start_order:
            agent = self.agents[agent_name]
            await agent.start()
            print(f"[TradingPipeline] Started {agent_name}")
            await asyncio.sleep(0.5)  # Small delay between starts
            
        print("[TradingPipeline] All agents started successfully")
        
    async def stop(self) -> None:
        """Stop all agents gracefully."""
        self.is_running = False
        print("[TradingPipeline] Stopping all agents...")
        
        # Stop agents in reverse order
        stop_order = ["monitor", "execution", "alpha", "risk", "feature", "macro", "data_feed"]
        
        for agent_name in stop_order:
            if agent_name in self.agents:
                agent = self.agents[agent_name]
                await agent.stop()
                print(f"[TradingPipeline] Stopped {agent_name}")
                
        if self.redis_client:
            await self.redis_client.close()
            
        print("[TradingPipeline] All agents stopped")
        
    async def run_forever(self) -> None:
        """Run the pipeline in daemon mode."""
        try:
            await self.initialize()
            await self.start()
            
            print("[TradingPipeline] Running in daemon mode... Press Ctrl+C to stop")
            
            # Run agents concurrently
            agent_tasks = []
            for agent_name, agent in self.agents.items():
                task = asyncio.create_task(agent.run_forever())
                agent_tasks.append(task)
                
            # Monitor pipeline health
            monitor_task = asyncio.create_task(self._monitor_pipeline_health())
            agent_tasks.append(monitor_task)
            
            # Wait for all tasks (will run forever until interrupted)
            await asyncio.gather(*agent_tasks)
            
        except KeyboardInterrupt:
            print("\n[TradingPipeline] Received shutdown signal")
        except Exception as e:
            print(f"[TradingPipeline] Fatal error: {e}")
        finally:
            await self.stop()
            
    async def _monitor_pipeline_health(self) -> None:
        """Monitor overall pipeline health."""
        while self.is_running:
            try:
                # Collect agent statuses
                statuses = {}
                for agent_name, agent in self.agents.items():
                    statuses[agent_name] = {
                        "is_running": agent.is_running,
                        "last_update": agent.last_update.isoformat() if agent.last_update else None,
                        "metrics": agent.get_metrics()
                    }
                    
                # Publish pipeline status
                pipeline_status = {
                    "timestamp": int(time.time() * 1000),
                    "is_running": self.is_running,
                    "agents": statuses
                }
                
                await self.redis_client.set(
                    "pipeline:status",
                    json.dumps(pipeline_status),
                    ex=300  # 5min expiry
                )
                
                # Check for dead agents
                current_time = datetime.now()
                for agent_name, agent in self.agents.items():
                    if agent.last_update:
                        time_since_update = (current_time - agent.last_update).total_seconds()
                        if time_since_update > 300:  # 5 minutes without update
                            print(f"[WARNING] Agent {agent_name} appears to be stalled")
                            
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                print(f"[TradingPipeline] Health monitoring error: {e}")
                await asyncio.sleep(60)


class HostAgent(BaseAgent):
    """Main host agent that orchestrates the trading pipeline."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Host", config)
        self.pipeline = TradingPipeline(config or {})
        
    async def start(self) -> None:
        """Start the host agent and pipeline."""
        self.logger.info("Starting Host Agent and Trading Pipeline")
        await self.pipeline.initialize()
        await self.pipeline.start()
        
    async def stop(self) -> None:
        """Stop the host agent and pipeline."""
        self.logger.info("Stopping Host Agent and Trading Pipeline")
        await self.pipeline.stop()
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process commands for the pipeline."""
        command = data.get("command")
        
        if command == "get_status":
            return await self.get_pipeline_status()
        elif command == "pause_trading":
            return await self.pause_trading()
        elif command == "resume_trading":
            return await self.resume_trading()
        elif command == "emergency_stop":
            return await self.emergency_stop()
            
        return None
        
    async def get_pipeline_status(self) -> Dict[str, Any]:
        """Get comprehensive pipeline status."""
        agent_statuses = {}
        
        for agent_name, agent in self.pipeline.agents.items():
            if hasattr(agent, f"get_{agent_name}_status"):
                status_method = getattr(agent, f"get_{agent_name}_status")
                agent_statuses[agent_name] = await status_method()
            else:
                agent_statuses[agent_name] = agent.get_metrics()
                
        return {
            "pipeline": {
                "is_running": self.pipeline.is_running,
                "agents_count": len(self.pipeline.agents)
            },
            "agents": agent_statuses
        }
        
    async def pause_trading(self) -> Dict[str, Any]:
        """Pause trading activity."""
        self.logger.info("Pausing trading activity")
        
        # Pause execution agent
        if "execution" in self.pipeline.agents:
            self.pipeline.agents["execution"].is_running = False
            
        return {"status": "paused", "message": "Trading activity paused"}
        
    async def resume_trading(self) -> Dict[str, Any]:
        """Resume trading activity."""
        self.logger.info("Resuming trading activity")
        
        # Resume execution agent
        if "execution" in self.pipeline.agents:
            self.pipeline.agents["execution"].is_running = True
            
        return {"status": "resumed", "message": "Trading activity resumed"}
        
    async def emergency_stop(self) -> Dict[str, Any]:
        """Emergency stop all trading."""
        self.logger.critical("EMERGENCY STOP INITIATED")
        
        # Stop all agents immediately
        await self.pipeline.stop()
        
        return {"status": "stopped", "message": "Emergency stop completed"}