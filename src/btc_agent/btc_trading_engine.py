"""Main BTC Trading Engine - Orchestrates all agents and data flows."""
import asyncio
import json
import logging
import time
from typing import Dict, List, Optional

import redis.asyncio as redis

from .data.binance_stream import BinanceStreamConnector
from .data.feature_engine import FeatureEngine
from .execution.execution_agent import ExecutionAgent
from .execution.risk_agent import RiskAgent
from .infra.settings import AppSettings
from .strategy.alpha_agent import AlphaAgent
from .strategy.meta_bandit_agent import MetaBanditAgent, EnsembleSignal
from .strategy.parameter_tuner_agent import ParameterTunerAgent

logger = logging.getLogger(__name__)


class BTCTradingEngine:
    """Main trading engine orchestrating all components."""
    
    def __init__(self, settings: AppSettings):
        self.settings = settings
        
        # Initialize components
        self.stream_connector = BinanceStreamConnector(settings.redis.url)
        self.feature_engine = FeatureEngine(max_history=1000)
        self.parameter_tuner = ParameterTunerAgent(
            optimization_interval_ms=60000,  # 1 minute
            redis_url=settings.redis.url
        )
        self.meta_bandit = MetaBanditAgent(
            update_interval_ms=settings.trading.meta_bandit_update_interval_ms,
            redis_url=settings.redis.url
        )
        self.alpha_agent = AlphaAgent()  # Keep for legacy compatibility
        self.risk_agent = RiskAgent()
        self.execution_agent = ExecutionAgent(
            api_key=settings.binance.api_key,
            api_secret=settings.binance.api_secret,
            testnet=settings.binance.testnet
        )
        
        # Redis client for data consumption
        self.redis_client = redis.from_url(settings.redis.url)
        
        # Engine state
        self._running = False
        self._tasks: List[asyncio.Task] = []
        self._current_signal: Optional[EnsembleSignal] = None
        self._last_feature_update = 0
        self._last_risk_check = 0
        self._last_parameter_update = 0
        
        # Performance metrics
        self.metrics = {
            "total_signals_generated": 0,
            "total_trades_executed": 0,
            "total_pnl": 0.0,
            "avg_signal_to_execution_ms": 0.0,
            "uptime_start": int(time.time() * 1000)
        }
        
    async def start(self):
        """Start the trading engine."""
        logger.info("Starting BTC Trading Engine...")
        
        # Start all components
        await self.stream_connector.start()
        await self.execution_agent.start()
        await self.parameter_tuner.initialize()
        await self.meta_bandit.initialize()
        
        self._running = True
        
        # Start main processing loops
        self._tasks = [
            asyncio.create_task(self._data_processing_loop()),
            asyncio.create_task(self._parameter_optimization_loop()),
            asyncio.create_task(self._signal_generation_loop()),
            asyncio.create_task(self._execution_loop()),
            asyncio.create_task(self._risk_monitoring_loop()),
            asyncio.create_task(self._metrics_logging_loop())
        ]
        
        logger.info("BTC Trading Engine started successfully")
        
    async def stop(self):
        """Stop the trading engine."""
        logger.info("Stopping BTC Trading Engine...")
        
        self._running = False
        
        # Cancel all tasks
        for task in self._tasks:
            task.cancel()
            
        # Stop components
        await self.stream_connector.stop()
        await self.execution_agent.stop()
        await self.parameter_tuner.close()
        await self.meta_bandit.close()
        await self.redis_client.close()
        
        logger.info("BTC Trading Engine stopped")
        
    async def _data_processing_loop(self):
        """Main data processing and feature computation loop."""
        while self._running:
            try:
                current_time = int(time.time() * 1000)
                
                # Check if it's time to update features
                if current_time - self._last_feature_update < self.settings.trading.feature_update_interval_ms:
                    await asyncio.sleep(0.1)
                    continue
                    
                # Read latest kline data from Redis
                kline_data = await self._consume_kline_data()
                if kline_data:
                    # Update feature engine with new kline data
                    self.feature_engine.update_klines(kline_data)
                    
                    # Update risk agent with market data
                    await self._update_risk_market_data()
                    
                    self._last_feature_update = current_time
                    
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error in data processing loop: {e}")
                await asyncio.sleep(1)
                
    async def _parameter_optimization_loop(self):
        """Parameter optimization and ensemble update loop."""
        while self._running:
            try:
                current_time = int(time.time() * 1000)
                
                # Run parameter optimization every minute
                if current_time - self._last_parameter_update > 60000:  # 1 minute
                    logger.info("Running parameter optimization...")
                    
                    # Optimize parameters
                    new_parameters = await self.parameter_tuner.optimize_parameters()
                    
                    if new_parameters:
                        # Update MetaBandit with new parameters
                        self.meta_bandit.update_parameter_sets(new_parameters)
                        
                        logger.info(f"Updated ensemble with {len(new_parameters)} parameter sets")
                        
                        # Log parameter details
                        for i, param in enumerate(new_parameters):
                            logger.info(f"  Param #{i+1}: EMA({param.ema_short},{param.ema_long}) "
                                      f"RSI({param.rsi_period},{param.rsi_oversold:.1f},{param.rsi_overbought:.1f}) "
                                      f"Score={param.score:.4f}")
                    else:
                        logger.warning("Parameter optimization returned no results")
                        
                    self._last_parameter_update = current_time
                    
                await asyncio.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                logger.error(f"Error in parameter optimization loop: {e}")
                await asyncio.sleep(30)  # Wait longer on error
                
    async def _signal_generation_loop(self):
        """Enhanced ensemble signal generation loop."""
        while self._running:
            try:
                # Compute latest features
                features = self.feature_engine.compute_features()
                if not features or "error" in features:
                    await asyncio.sleep(0.5)
                    continue
                    
                # Check computation performance
                computation_time = features.get("computation_time_ms", 0)
                if computation_time > 5:  # Alert if >5ms
                    logger.warning(f"Slow feature computation: {computation_time:.2f}ms")
                    
                # Generate ensemble signal using meta-bandit
                ensemble_signal = self.meta_bandit.generate_ensemble_signal(features)
                
                if (ensemble_signal and 
                    ensemble_signal.confidence >= self.settings.trading.min_signal_confidence):
                    
                    # Set current price
                    ensemble_signal.price = features.get("current_price", 0)
                    
                    self._current_signal = ensemble_signal
                    self.metrics["total_signals_generated"] += 1
                    
                    # Log ensemble signal details
                    contributing_count = len(ensemble_signal.contributing_params)
                    top_param_reason = ensemble_signal.contributing_params[0][2] if contributing_count > 0 else "No reason"
                    
                    logger.info(f"Ensemble signal: {ensemble_signal.signal_type} "
                              f"conf={ensemble_signal.confidence:.3f} "
                              f"params={contributing_count} | {top_param_reason}")
                    
                    # Log contributing parameters
                    for param_id, weight, reason in ensemble_signal.contributing_params[:2]:  # Top 2
                        logger.debug(f"  {param_id}: w={weight:.3f} | {reason}")
                    
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error in signal generation loop: {e}")
                await asyncio.sleep(1)
                
    async def _execution_loop(self):
        """Order execution and position management loop."""
        while self._running:
            try:
                if not self._current_signal:
                    await asyncio.sleep(0.1)
                    continue
                    
                ensemble_signal = self._current_signal
                self._current_signal = None  # Process signal once
                
                signal_start_time = time.perf_counter()
                
                # Risk check before execution
                current_prices = {"BTCUSDT": ensemble_signal.price}
                risk_actions = self.risk_agent.check_position_risks(current_prices)
                
                # Handle risk actions first
                for position_id, action, details in risk_actions:
                    if action == "close_immediately":
                        await self._emergency_close_position(position_id, details)
                    elif action == "reduce_size":
                        await self._reduce_position_size(position_id, details)
                        
                # Create features dict for risk evaluation
                signal_features = {
                    "current_price": ensemble_signal.price,
                    "ensemble_confidence": ensemble_signal.confidence,
                    "contributing_params": len(ensemble_signal.contributing_params)
                }
                
                # Evaluate if signal should be executed
                position_size = self._calculate_position_size(ensemble_signal)
                
                allowed, adjusted_size, reason = self.risk_agent.evaluate_new_position_risk(
                    ensemble_signal.signal_type, position_size, ensemble_signal.price, signal_features
                )
                
                if not allowed:
                    logger.info(f"Ensemble signal blocked by risk agent: {reason}")
                    continue
                    
                if adjusted_size != position_size:
                    logger.info(f"Position size adjusted: {position_size:.4f} -> {adjusted_size:.4f} | {reason}")
                    
                # Execute the trade
                try:
                    order_side = "BUY" if ensemble_signal.signal_type == "long" else "SELL"
                    
                    order_response = await self.execution_agent.execute_market_order(
                        symbol="BTCUSDT",
                        side=order_side,
                        quantity=abs(adjusted_size)
                    )
                    
                    execution_latency = (time.perf_counter() - signal_start_time) * 1000
                    
                    logger.info(f"Ensemble order executed: {order_response.order_id} | "
                              f"Latency: {execution_latency:.1f}ms | "
                              f"Size: {adjusted_size:.4f}")
                    
                    # Update performance tracking for each contributing parameter
                    for param_id, param_weight, _ in ensemble_signal.contributing_params:
                        trade_result = {
                            'pnl': 0.0,  # Will be updated when position closes
                            'entry_price': ensemble_signal.price,
                            'signal_confidence': ensemble_signal.confidence,
                            'param_weight': param_weight,
                            'execution_latency_ms': execution_latency
                        }
                        
                        # Store for later PnL tracking
                        setattr(order_response, 'ensemble_params', ensemble_signal.contributing_params)
                        setattr(order_response, 'signal_confidence', ensemble_signal.confidence)
                    
                    # Update metrics
                    self.metrics["total_trades_executed"] += 1
                    current_avg = self.metrics["avg_signal_to_execution_ms"]
                    total_trades = self.metrics["total_trades_executed"]
                    self.metrics["avg_signal_to_execution_ms"] = (
                        (current_avg * (total_trades - 1) + execution_latency) / total_trades
                    )
                    
                    # Alert on high execution latency
                    if execution_latency > self.settings.monitoring.max_latency_ms:
                        logger.warning(f"High execution latency: {execution_latency:.1f}ms")
                        
                except Exception as e:
                    logger.error(f"Ensemble order execution failed: {e}")
                    
                    # Log which parameters contributed to failed execution
                    param_ids = [p[0] for p in ensemble_signal.contributing_params]
                    logger.error(f"Failed execution involved parameters: {param_ids}")
                    
            except Exception as e:
                logger.error(f"Error in execution loop: {e}")
                await asyncio.sleep(1)
                
    async def _risk_monitoring_loop(self):
        """Continuous risk monitoring and position updates."""
        while self._running:
            try:
                current_time = int(time.time() * 1000)
                
                if current_time - self._last_risk_check < self.settings.trading.risk_check_interval_ms:
                    await asyncio.sleep(1)
                    continue
                    
                # Update positions from exchange
                positions = await self.execution_agent.get_positions()
                
                # Update risk agent with current positions
                for position in positions:
                    position_data = {
                        "symbol": position.symbol,
                        "size": position.size if position.side == "LONG" else -position.size,
                        "entry_price": position.entry_price,
                        "leverage": position.leverage,
                        "entry_time": current_time - 60000  # Approximate, ideally track this
                    }
                    self.risk_agent.update_position(f"{position.symbol}_{position.side}", position_data)
                    
                self._last_risk_check = current_time
                
            except Exception as e:
                logger.error(f"Error in risk monitoring loop: {e}")
                await asyncio.sleep(5)
                
    async def _metrics_logging_loop(self):
        """Periodic metrics logging and monitoring."""
        while self._running:
            try:
                await asyncio.sleep(60)  # Log every minute
                
                # Get comprehensive metrics
                execution_stats = self.execution_agent.get_execution_stats()
                risk_summary = self.risk_agent.get_risk_summary()
                meta_bandit_stats = self.meta_bandit.get_performance_summary()
                parameter_tuner_stats = self.parameter_tuner.get_optimization_stats()
                
                uptime_ms = int(time.time() * 1000) - self.metrics["uptime_start"]
                uptime_hours = uptime_ms / (60 * 60 * 1000)
                
                logger.info(f"=== ENHANCED METRICS ({uptime_hours:.1f}h uptime) ===")
                
                # Core performance metrics
                logger.info(f"Signals: {self.metrics['total_signals_generated']}, Trades: {self.metrics['total_trades_executed']}")
                logger.info(f"Avg execution latency: {execution_stats.get('avg_latency_ms', 0):.1f}ms")
                logger.info(f"Success rate: {execution_stats.get('success_rate', 0):.1%}")
                logger.info(f"Active positions: {execution_stats.get('active_positions_count', 0)}")
                logger.info(f"Daily PnL: {risk_summary.get('daily_pnl', 0):.4f}")
                logger.info(f"Portfolio risk: {risk_summary.get('portfolio_risk_score', 0):.2f}")
                
                # Parameter tuning metrics
                if parameter_tuner_stats:
                    logger.info(f"Parameter optimizations: {parameter_tuner_stats.get('total_optimizations', 0)}")
                    logger.info(f"Avg optimization time: {parameter_tuner_stats.get('avg_optimization_time_ms', 0):.0f}ms")
                    logger.info(f"Data history length: {parameter_tuner_stats.get('data_history_length', 0)}")
                    logger.info(f"Best current score: {parameter_tuner_stats.get('best_current_score', 0):.4f}")
                
                # Ensemble performance metrics
                if meta_bandit_stats:
                    logger.info(f"Active parameters: {meta_bandit_stats.get('total_parameters', 0)}")
                    logger.info(f"Learning rate: {meta_bandit_stats.get('learning_rate', 0):.3f}")
                    logger.info(f"Recent trades tracked: {meta_bandit_stats.get('recent_trades_count', 0)}")
                    
                    top_performer = meta_bandit_stats.get('top_performer')
                    if top_performer:
                        logger.info(f"Top performer: {top_performer['param_id']} "
                                  f"(weight={top_performer['weight']:.3f}, "
                                  f"success_rate={top_performer['success_rate']:.2%}, "
                                  f"confidence={top_performer['confidence']:.3f})")
                
                # System health warnings
                if execution_stats.get('avg_latency_ms', 0) > 200:
                    logger.warning("⚠️  High execution latency detected")
                if parameter_tuner_stats.get('avg_optimization_time_ms', 0) > 1000:
                    logger.warning("⚠️  Slow parameter optimization detected")
                if meta_bandit_stats.get('total_parameters', 0) == 0:
                    logger.warning("⚠️  No active parameters in ensemble")
                
            except Exception as e:
                logger.error(f"Error in metrics logging: {e}")
                
    async def _consume_kline_data(self) -> Optional[List[Dict]]:
        """Consume latest kline data from Redis streams."""
        try:
            # Read latest kline messages
            streams = {"binance:btcusdt@kline_1m": "$"}
            messages = await self.redis_client.xread(streams, count=10, block=100)
            
            kline_data = []
            for stream, msgs in messages:
                for msg_id, fields in msgs:
                    data = json.loads(fields[b"data"])
                    # Only process closed klines
                    if data.get("k", {}).get("x", False):  # kline is closed
                        kline_data.append(data["k"])
                        
            return kline_data if kline_data else None
            
        except Exception as e:
            logger.error(f"Error consuming kline data: {e}")
            return None
            
    async def _update_risk_market_data(self):
        """Update risk agent with latest market data."""
        try:
            # Consume OI and funding rate data
            oi_data = await self._consume_latest_stream_data("binance:btcusdt@openInterest")
            funding_data = await self._consume_latest_stream_data("binance:btcusdt@fundingRate")
            liquidation_data = await self._consume_latest_stream_data("binance:btcusdt@forceOrder")
            
            if oi_data:
                self.risk_agent.update_market_data("open_interest", oi_data)
            if funding_data:
                self.risk_agent.update_market_data("funding_rate", funding_data)
            if liquidation_data:
                self.risk_agent.update_market_data("liquidation", liquidation_data)
                
        except Exception as e:
            logger.error(f"Error updating risk market data: {e}")
            
    async def _consume_latest_stream_data(self, stream_key: str) -> Optional[Dict]:
        """Consume latest data from a specific Redis stream."""
        try:
            streams = {stream_key: "$"}
            messages = await self.redis_client.xread(streams, count=1, block=50)
            
            for stream, msgs in messages:
                for msg_id, fields in msgs:
                    return json.loads(fields[b"data"])
                    
            return None
            
        except:
            return None
            
    def _calculate_position_size(self, ensemble_signal: EnsembleSignal) -> float:
        """Calculate position size based on ensemble confidence and portfolio rules."""
        base_size = self.settings.trading.max_position_size
        
        # Adjust size based on ensemble confidence
        confidence_multiplier = ensemble_signal.confidence
        
        # Ensemble-specific adjustments
        param_count_bonus = min(0.2, len(ensemble_signal.contributing_params) * 0.05)  # Max 20% bonus for 4+ params
        
        # Get current features for volatility assessment
        features = self.feature_engine.compute_features()
        volatility_multiplier = 1.0
        
        if features:
            atr = features.get("atr_14") 
            if atr and ensemble_signal.price:
                # Reduce size in high volatility environments
                volatility_ratio = atr / ensemble_signal.price
                if volatility_ratio > 0.02:  # >2% ATR
                    volatility_multiplier = 0.7
                elif volatility_ratio < 0.01:  # Low volatility
                    volatility_multiplier = 1.1  # Slight size increase
                    
        # Calculate final position size
        position_size = (base_size * confidence_multiplier * 
                        (1 + param_count_bonus) * volatility_multiplier)
        
        return min(position_size, self.settings.trading.max_position_size)
        
    async def _emergency_close_position(self, position_id: str, details: Dict):
        """Emergency close position due to risk violation."""
        try:
            symbol = position_id.split("_")[0]
            position_side = position_id.split("_")[1]
            
            order_response = await self.execution_agent.close_position(symbol, position_side)
            
            if order_response:
                logger.warning(f"Emergency position close: {position_id} | Reason: {details['reason']}")
            else:
                logger.error(f"Failed to emergency close position: {position_id}")
                
        except Exception as e:
            logger.error(f"Error in emergency position close: {e}")
            
    async def _reduce_position_size(self, position_id: str, details: Dict):
        """Reduce position size due to risk concerns."""
        try:
            # This would implement partial position closing
            logger.info(f"Position size reduction triggered: {position_id} | {details['reason']}")
            
        except Exception as e:
            logger.error(f"Error reducing position size: {e}")