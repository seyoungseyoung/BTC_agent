"""AlphaAgent - Advanced multi-strategy signal generation with ensemble learning."""

import asyncio
import json
import time
import numpy as np
import redis.asyncio as redis
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta

from ..base_agent import BaseAgent
from .strategies import (
    MicroTrendReversalStrategy,
    ETFPairScalpingStrategy,
    OrderBookImbalanceStrategy,
    NewsShockFilterStrategy,
    RLSizerStrategy
)


class AlphaAgent(BaseAgent):
    """Advanced multi-strategy alpha generation agent with Thompson Sampling."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Alpha", config)
        self.redis_client = None
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        self.min_confidence_threshold = self.config.get("min_confidence", 0.6)
        self.max_signals_per_minute = self.config.get("max_signals_per_minute", 5)
        self.ensemble_voting = self.config.get("ensemble_voting", True)
        
        # Initialize strategies
        self.strategies = {
            "micro_trend": MicroTrendReversalStrategy(self.config.get("micro_trend", {})),
            "etf_pair": ETFPairScalpingStrategy(self.config.get("etf_pair", {})),
            "orderbook": OrderBookImbalanceStrategy(self.config.get("orderbook", {})),
            "news_shock": NewsShockFilterStrategy(self.config.get("news_shock", {})),
            "rl_sizer": RLSizerStrategy(self.config.get("rl_sizer", {}))
        }
        
        # Thompson Sampling parameters for strategy weighting
        self.strategy_weights = {name: {"alpha": 1.0, "beta": 1.0} for name in self.strategies.keys()}
        self.strategy_performance = {name: {"wins": 0, "losses": 0, "total_pnl": 0.0} for name in self.strategies.keys()}
        
        # Signal tracking
        self.signals_generated = 0
        self.last_signal_time = 0
        self.recent_signals = []
        
        # Latest market data cache
        self.latest_features = {}
        self.latest_market_data = {}
        
    async def start(self) -> None:
        """Initialize Redis connection and start signal generation."""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("AlphaAgent connected to Redis")
            
            # Start main processing loops
            asyncio.create_task(self._consume_features())
            asyncio.create_task(self._consume_market_data())
            asyncio.create_task(self._signal_generation_loop())
            asyncio.create_task(self._strategy_weight_update_loop())
            
        except Exception as e:
            self.logger.error(f"Failed to start AlphaAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("AlphaAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming data and generate trading signals."""
        try:
            # Update internal state based on data type
            if "features" in data:
                self.latest_features = json.loads(data["features"])
            elif "market_data" in data:
                self.latest_market_data = data
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing data in AlphaAgent: {e}")
            return None
            
    async def _consume_features(self) -> None:
        """Consume features from FeatureAgent."""
        while self.is_running:
            try:
                # Read latest features
                result = await self.redis_client.xread(
                    {"market:features": "$"}, 
                    count=1, 
                    block=100
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        features_data = {
                            "features": fields[b"features"].decode(),
                            "timestamp": fields[b"timestamp"].decode(),
                            "agent": fields[b"agent"].decode()
                        }
                        await self.process(features_data)
                        
            except Exception as e:
                self.logger.error(f"Error consuming features: {e}")
                await asyncio.sleep(1)
                
    async def _consume_market_data(self) -> None:
        """Consume market data for additional context."""
        streams = ["market:depth", "market:trades", "market:liquidations"]
        
        while self.is_running:
            try:
                result = await self.redis_client.xread(
                    {stream: "$" for stream in streams},
                    count=5,
                    block=100
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        market_data = {
                            "stream": stream_name.decode(),
                            "data": json.loads(fields[b"data"].decode()),
                            "market_data": True
                        }
                        await self.process(market_data)
                        
            except Exception as e:
                self.logger.error(f"Error consuming market data: {e}")
                await asyncio.sleep(1)
                
    async def _signal_generation_loop(self) -> None:
        """Main signal generation loop."""
        while self.is_running:
            try:
                current_time = time.time()
                
                # Rate limiting
                if (current_time - self.last_signal_time) < 1.0:  # Min 1 second between signals
                    await asyncio.sleep(0.1)
                    continue
                    
                # Check if we have sufficient data
                if not self.latest_features:
                    await asyncio.sleep(0.5)
                    continue
                    
                # Generate ensemble signal
                ensemble_signal = await self._generate_ensemble_signal()
                
                if ensemble_signal:
                    await self._publish_signal(ensemble_signal)
                    self.signals_generated += 1
                    self.last_signal_time = current_time
                    self.update_metric("signals_generated", self.signals_generated)
                    
                await asyncio.sleep(0.01)  # 10ms loop
                
            except Exception as e:
                self.logger.error(f"Error in signal generation loop: {e}")
                await asyncio.sleep(1)
                
    async def _generate_ensemble_signal(self) -> Optional[Dict[str, Any]]:
        """Generate ensemble signal using Thompson Sampling weighted strategies."""
        try:
            # Collect signals from all strategies
            strategy_signals = {}
            
            for strategy_name, strategy in self.strategies.items():
                if not strategy.is_active:
                    continue
                    
                try:
                    signal = await strategy.generate_signal(self.latest_features, self.latest_market_data)
                    if signal:
                        strategy_signals[strategy_name] = signal
                except Exception as e:
                    self.logger.debug(f"Error in strategy {strategy_name}: {e}")
                    
            if not strategy_signals:
                return None
                
            # Apply Thompson Sampling for ensemble weighting
            ensemble_signal = await self._apply_thompson_sampling(strategy_signals)
            
            return ensemble_signal
            
        except Exception as e:
            self.logger.error(f"Error generating ensemble signal: {e}")
            return None
            
    async def _apply_thompson_sampling(self, strategy_signals: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        \"\"\"Apply Thompson Sampling to weight strategy signals.\"\"\"\n        try:\n            # Sample from Beta distributions for each strategy\n            strategy_samples = {}\n            \n            for strategy_name in strategy_signals.keys():\n                alpha = self.strategy_weights[strategy_name][\"alpha\"]\n                beta = self.strategy_weights[strategy_name][\"beta\"]\n                # Sample from Beta distribution\n                sample = np.random.beta(alpha, beta)\n                strategy_samples[strategy_name] = sample\n                \n            # Calculate weighted votes\n            long_vote = 0.0\n            short_vote = 0.0\n            total_weight = 0.0\n            \n            signal_details = []\n            \n            for strategy_name, signal in strategy_signals.items():\n                weight = strategy_samples[strategy_name]\n                confidence = signal.get(\"confidence\", 0.5)\n                weighted_confidence = weight * confidence\n                \n                if signal[\"signal\"] == \"long\":\n                    long_vote += weighted_confidence\n                elif signal[\"signal\"] == \"short\":\n                    short_vote += weighted_confidence\n                    \n                total_weight += weight\n                \n                signal_details.append({\n                    \"strategy\": strategy_name,\n                    \"signal\": signal[\"signal\"],\n                    \"confidence\": confidence,\n                    \"weight\": weight,\n                    \"weighted_confidence\": weighted_confidence,\n                    \"reason\": signal.get(\"reason\", \"\")\n                })\n                \n            if total_weight == 0:\n                return None\n                \n            # Normalize votes\n            long_vote_norm = long_vote / total_weight if total_weight > 0 else 0\n            short_vote_norm = short_vote / total_weight if total_weight > 0 else 0\n            \n            # Determine final signal\n            if long_vote_norm > short_vote_norm and long_vote_norm > self.min_confidence_threshold:\n                final_signal = \"long\"\n                final_confidence = long_vote_norm\n            elif short_vote_norm > long_vote_norm and short_vote_norm > self.min_confidence_threshold:\n                final_signal = \"short\"\n                final_confidence = short_vote_norm\n            else:\n                return None  # No clear consensus\n                \n            # Calculate position size using RLSizer\n            base_signal_info = {\n                \"signal\": final_signal,\n                \"confidence\": final_confidence\n            }\n            \n            position_size = 0.02  # Default 2%\n            if \"rl_sizer\" in self.strategies:\n                # This would require account balance info\n                account_balance = 10000  # Placeholder\n                position_size = self.strategies[\"rl_sizer\"].calculate_position_size(\n                    base_signal_info, account_balance\n                )\n                \n            return {\n                \"strategy\": \"AlphaEnsemble\",\n                \"signal\": final_signal,\n                \"confidence\": final_confidence,\n                \"position_size\": position_size,\n                \"entry_price\": self.latest_features.get(\"price\", 0),\n                \"timestamp\": int(time.time() * 1000),\n                \"ensemble_details\": {\n                    \"long_vote\": long_vote_norm,\n                    \"short_vote\": short_vote_norm,\n                    \"participating_strategies\": len(strategy_signals),\n                    \"strategy_details\": signal_details\n                },\n                \"reason\": f\"Ensemble: {len(strategy_signals)} strategies, confidence {final_confidence:.3f}\"\n            }\n            \n        except Exception as e:\n            self.logger.error(f\"Error in Thompson Sampling: {e}\")\n            return None\n            \n    async def _publish_signal(self, signal: Dict[str, Any]) -> None:\n        \"\"\"Publish generated signal to Redis.\"\"\"\n        try:\n            # Log the signal\n            self.log_trade_signal(\n                signal[\"signal\"], \n                signal[\"entry_price\"], \n                signal[\"confidence\"],\n                signal.get(\"ensemble_details\", {})\n            )\n            \n            # Publish to signals stream\n            stream_data = {\n                \"signal\": json.dumps(signal),\n                \"timestamp\": str(signal[\"timestamp\"]),\n                \"agent\": self.name\n            }\n            \n            await self.redis_client.xadd(\"trading:signals\", stream_data, maxlen=1000)\n            \n            # Also publish to latest signal key for quick access\n            await self.redis_client.set(\"latest:signal\", json.dumps(signal), ex=60)  # 1min expiry\n            \n            # Track recent signals\n            self.recent_signals.append(signal)\n            if len(self.recent_signals) > 100:\n                self.recent_signals = self.recent_signals[-100:]\n                \n        except Exception as e:\n            self.logger.error(f\"Error publishing signal: {e}\")\n            \n    async def _strategy_weight_update_loop(self) -> None:\n        \"\"\"Update strategy weights based on performance.\"\"\"\n        while self.is_running:\n            try:\n                # Update weights every 5 minutes\n                await asyncio.sleep(300)\n                \n                for strategy_name, strategy in self.strategies.items():\n                    performance = strategy.get_performance_metrics()\n                    \n                    # Update Thompson Sampling parameters\n                    wins = performance.get(\"total_trades\", 0) * performance.get(\"win_rate\", 0)\n                    losses = performance.get(\"total_trades\", 0) * (1 - performance.get(\"win_rate\", 0))\n                    \n                    # Update Beta distribution parameters\n                    self.strategy_weights[strategy_name][\"alpha\"] = 1.0 + wins\n                    self.strategy_weights[strategy_name][\"beta\"] = 1.0 + losses\n                    \n                    # Store performance metrics\n                    self.strategy_performance[strategy_name] = {\n                        \"wins\": wins,\n                        \"losses\": losses,\n                        \"total_pnl\": performance.get(\"avg_pnl\", 0) * performance.get(\"total_trades\", 0),\n                        \"win_rate\": performance.get(\"win_rate\", 0),\n                        \"recent_performance\": performance.get(\"recent_performance\", 0)\n                    }\n                    \n                self.logger.info(f\"Updated strategy weights: {self.strategy_weights}\")\n                \n            except Exception as e:\n                self.logger.error(f\"Error updating strategy weights: {e}\")\n                \n    async def update_strategy_performance(self, strategy_name: str, success: bool, pnl: float) -> None:\n        \"\"\"Update performance for a specific strategy.\"\"\"\n        if strategy_name in self.strategies:\n            self.strategies[strategy_name].update_performance(pnl, success)\n            \n            # Update RL sizer if trade completed\n            if strategy_name != \"rl_sizer\":\n                self.strategies[\"rl_sizer\"].update_trade_result(success, pnl)\n                \n    async def get_strategy_status(self) -> Dict[str, Any]:\n        \"\"\"Get detailed status of all strategies.\"\"\"\n        strategy_status = {}\n        \n        for strategy_name, strategy in self.strategies.items():\n            performance = strategy.get_performance_metrics()\n            weights = self.strategy_weights.get(strategy_name, {\"alpha\": 1, \"beta\": 1})\n            \n            strategy_status[strategy_name] = {\n                \"is_active\": strategy.is_active,\n                \"performance\": performance,\n                \"thompson_sampling\": {\n                    \"alpha\": weights[\"alpha\"],\n                    \"beta\": weights[\"beta\"],\n                    \"expected_success_rate\": weights[\"alpha\"] / (weights[\"alpha\"] + weights[\"beta\"])\n                }\n            }\n            \n        return {\n            \"agent\": self.name,\n            \"status\": \"healthy\" if self.is_running else \"stopped\",\n            \"signals_generated\": self.signals_generated,\n            \"strategies\": strategy_status,\n            \"recent_signals_count\": len(self.recent_signals),\n            \"min_confidence_threshold\": self.min_confidence_threshold\n        }\n        \n    async def get_latest_signal(self) -> Optional[Dict[str, Any]]:\n        \"\"\"Get the latest generated signal.\"\"\"\n        try:\n            signal_json = await self.redis_client.get(\"latest:signal\")\n            if signal_json:\n                return json.loads(signal_json)\n        except Exception as e:\n            self.logger.error(f\"Error retrieving latest signal: {e}\")\n        return None