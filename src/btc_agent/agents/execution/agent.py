"""ExecutionAgent - Ultra-low latency order execution with smart routing."""

import asyncio
import json
import time
import aiohttp
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
import redis.asyncio as redis
from enum import Enum

from ..base_agent import BaseAgent
from .slippage_tracker import SlippageTracker


class OrderStatus(Enum):
    """Order status enumeration."""
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL_FILLED = "PARTIAL_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class Order:
    """Order representation."""
    def __init__(self, order_id: str, signal: Dict[str, Any]):
        self.order_id = order_id
        self.signal = signal
        self.status = OrderStatus.PENDING
        self.created_at = datetime.now()
        self.submitted_at = None
        self.filled_at = None
        self.fill_price = None
        self.fill_quantity = 0
        self.commission = 0
        self.slippage_bps = 0
        self.execution_latency_ms = 0
        

class ExecutionAgent(BaseAgent):
    """High-performance order execution agent with smart routing and slippage management."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Execution", config)
        self.redis_client = None
        self.rest_session = None
        self.slippage_tracker = SlippageTracker(config.get("slippage_config", {}))
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        self.exchange = self.config.get("exchange", "binance")
        self.testnet = self.config.get("testnet", True)
        self.api_key = self.config.get("api_key", "")
        self.api_secret = self.config.get("api_secret", "")
        
        # Execution settings
        self.max_slippage_bps = self.config.get("max_slippage_bps", 10)  # 10 basis points
        self.max_latency_ms = self.config.get("max_latency_ms", 100)  # 100ms
        self.order_timeout_seconds = self.config.get("order_timeout", 30)
        self.use_market_orders = self.config.get("use_market_orders", False)
        self.smart_routing = self.config.get("smart_routing", True)
        
        # Order tracking
        self.active_orders: Dict[str, Order] = {}
        self.order_history: List[Order] = []
        self.total_orders_executed = 0
        self.total_volume_traded = 0
        
        # Performance metrics
        self.avg_execution_latency = 0
        self.avg_slippage = 0
        
    async def start(self) -> None:
        """Initialize connections and start execution loops."""
        try:
            # Setup Redis
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("ExecutionAgent connected to Redis")
            
            # Setup REST session
            self.rest_session = aiohttp.ClientSession()
            
            # Start processing loops
            asyncio.create_task(self._consume_signals())
            asyncio.create_task(self._order_monitoring_loop())
            asyncio.create_task(self._performance_reporting_loop())
            
        except Exception as e:
            self.logger.error(f"Failed to start ExecutionAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        # Cancel all active orders
        for order_id, order in self.active_orders.items():
            if order.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED]:
                await self._cancel_order(order)
                
        if self.rest_session:
            await self.rest_session.close()
            
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("ExecutionAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming trading signals."""
        try:
            signal_type = data.get("signal_type", "unknown")
            
            if signal_type == "trading_signal":
                await self._execute_signal(data)
            elif signal_type == "cancel_order":
                await self._handle_cancel_request(data)
            elif signal_type == "modify_order":
                await self._handle_modify_request(data)
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing execution request: {e}")
            return None
            
    async def _consume_signals(self) -> None:
        """Consume trading signals from AlphaAgent."""
        while self.is_running:
            try:
                # Read from signals stream
                result = await self.redis_client.xread(
                    {"trading:signals": "$"}, 
                    count=1, 
                    block=100
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        signal_data = json.loads(fields[b"signal"].decode())
                        
                        # Add metadata
                        signal_data["signal_type"] = "trading_signal"
                        signal_data["message_id"] = message_id.decode()
                        
                        await self.process(signal_data)
                        
            except Exception as e:
                self.logger.error(f"Error consuming signals: {e}")
                await asyncio.sleep(1)
                
    async def _execute_signal(self, signal: Dict[str, Any]) -> None:
        """Execute a trading signal with smart routing."""
        start_time = time.perf_counter()
        
        try:
            # Generate order ID
            order_id = f"ORD_{int(time.time() * 1000)}_{signal.get('strategy', 'unknown')}"
            
            # Create order object
            order = Order(order_id, signal)
            self.active_orders[order_id] = order
            
            # Pre-execution checks
            if not await self._pre_execution_checks(order):
                order.status = OrderStatus.REJECTED
                self.logger.warning(f"Order {order_id} rejected in pre-execution checks")
                return
                
            # Smart routing decision
            execution_params = await self._determine_execution_params(order)
            
            # Execute based on order type
            if execution_params["order_type"] == "MARKET":
                await self._execute_market_order(order, execution_params)
            else:
                await self._execute_limit_order(order, execution_params)
                
            # Record execution latency
            execution_latency = (time.perf_counter() - start_time) * 1000
            order.execution_latency_ms = execution_latency
            
            # Update metrics
            self.total_orders_executed += 1
            self.update_metric("total_orders", self.total_orders_executed)
            self.update_metric("avg_latency_ms", execution_latency)
            
        except Exception as e:
            self.logger.error(f"Error executing signal: {e}")
            if order_id in self.active_orders:
                self.active_orders[order_id].status = OrderStatus.REJECTED
                
    async def _pre_execution_checks(self, order: Order) -> bool:
        """Perform pre-execution risk and validity checks."""
        try:
            signal = order.signal
            
            # Check signal confidence
            if signal.get("confidence", 0) < 0.6:
                self.logger.debug(f"Signal confidence too low: {signal.get('confidence')}")
                return False
                
            # Check market conditions
            market_data = await self._get_current_market_data(signal.get("symbol", "BTCUSDT"))
            
            if not market_data:
                return False
                
            # Check spread
            spread_bps = ((market_data["ask"] - market_data["bid"]) / market_data["mid"]) * 10000
            if spread_bps > self.max_slippage_bps * 2:
                self.logger.warning(f"Spread too wide: {spread_bps:.2f} bps")
                return False
                
            # Predict slippage
            predicted_slippage = self.slippage_tracker.predict_slippage(
                signal.get("signal", "BUY"),
                signal.get("position_size", 0.01),
                spread_bps,
                market_data.get("volatility", 0)
            )
            
            if predicted_slippage["predicted_slippage_bps"] > self.max_slippage_bps:
                self.logger.warning(
                    f"Predicted slippage too high: {predicted_slippage['predicted_slippage_bps']:.2f} bps"
                )
                return False
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error in pre-execution checks: {e}")
            return False
            
    async def _determine_execution_params(self, order: Order) -> Dict[str, Any]:
        """Determine optimal execution parameters using smart routing."""
        signal = order.signal
        
        # Get current market data
        market_data = await self._get_current_market_data(signal.get("symbol", "BTCUSDT"))
        
        params = {
            "symbol": signal.get("symbol", "BTCUSDT"),
            "side": "BUY" if signal.get("signal") == "long" else "SELL",
            "quantity": self._calculate_order_quantity(signal, market_data),
            "order_type": "MARKET" if self.use_market_orders else "LIMIT"
        }
        
        # Smart routing logic
        if self.smart_routing and not self.use_market_orders:
            # Determine optimal limit price
            if params["side"] == "BUY":
                # Place slightly below ask for better fill probability
                params["price"] = market_data["bid"] + (market_data["ask"] - market_data["bid"]) * 0.3
            else:
                # Place slightly above bid
                params["price"] = market_data["ask"] - (market_data["ask"] - market_data["bid"]) * 0.3
                
            params["time_in_force"] = "IOC"  # Immediate or Cancel
            
        return params
        
    async def _execute_market_order(self, order: Order, params: Dict[str, Any]) -> None:
        """Execute a market order."""
        try:
            order.status = OrderStatus.SUBMITTED
            order.submitted_at = datetime.now()
            
            # Simulate execution for testing
            if self.testnet:
                await asyncio.sleep(0.01)  # Simulate network latency
                
                # Simulate fill
                market_data = await self._get_current_market_data(params["symbol"])
                order.fill_price = market_data["ask"] if params["side"] == "BUY" else market_data["bid"]
                order.fill_quantity = params["quantity"]
                order.status = OrderStatus.FILLED
                order.filled_at = datetime.now()
                
                # Record slippage
                expected_price = order.signal.get("entry_price", market_data["mid"])
                slippage_record = self.slippage_tracker.record_execution(
                    params["symbol"],
                    params["side"],
                    expected_price,
                    order.fill_price,
                    order.fill_quantity,
                    order.execution_latency_ms,
                    market_data["mid"]
                )
                
                order.slippage_bps = slippage_record.slippage_bps
                
                self.logger.info(
                    f"Order {order.order_id} FILLED: {params['side']} {params['quantity']} @ {order.fill_price} "
                    f"(slippage: {order.slippage_bps:.2f}bps)"
                )
                
            else:
                # Real execution would go here
                # response = await self._send_order_to_exchange(params)
                pass
                
        except Exception as e:
            self.logger.error(f"Error executing market order: {e}")
            order.status = OrderStatus.REJECTED
            
    async def _execute_limit_order(self, order: Order, params: Dict[str, Any]) -> None:
        """Execute a limit order with smart routing."""
        try:
            order.status = OrderStatus.SUBMITTED
            order.submitted_at = datetime.now()
            
            # Simulate execution for testing
            if self.testnet:
                await asyncio.sleep(0.02)  # Simulate network latency
                
                # Simulate partial fills
                market_data = await self._get_current_market_data(params["symbol"])
                
                # Check if order would fill
                if (params["side"] == "BUY" and params["price"] >= market_data["ask"]) or \
                   (params["side"] == "SELL" and params["price"] <= market_data["bid"]):
                    
                    order.fill_price = params["price"]
                    order.fill_quantity = params["quantity"]
                    order.status = OrderStatus.FILLED
                    order.filled_at = datetime.now()
                    
                    # Record execution
                    expected_price = order.signal.get("entry_price", market_data["mid"])
                    slippage_record = self.slippage_tracker.record_execution(
                        params["symbol"],
                        params["side"],
                        expected_price,
                        order.fill_price,
                        order.fill_quantity,
                        order.execution_latency_ms,
                        market_data["mid"]
                    )
                    
                    order.slippage_bps = slippage_record.slippage_bps
                    
                    self.logger.info(
                        f"Limit order {order.order_id} FILLED: {params['side']} {params['quantity']} @ {order.fill_price}"
                    )
                else:
                    # Order not immediately filled
                    order.status = OrderStatus.PENDING
                    self.logger.info(f"Limit order {order.order_id} placed, awaiting fill")
                    
            else:
                # Real execution would go here
                pass
                
        except Exception as e:
            self.logger.error(f"Error executing limit order: {e}")
            order.status = OrderStatus.REJECTED
            
    async def _cancel_order(self, order: Order) -> bool:
        """Cancel an active order."""
        try:
            if order.status in [OrderStatus.FILLED, OrderStatus.CANCELLED]:
                return False
                
            order.status = OrderStatus.CANCELLED
            self.logger.info(f"Order {order.order_id} cancelled")
            
            # Move to history
            self.order_history.append(order)
            del self.active_orders[order.order_id]
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error cancelling order: {e}")
            return False
            
    async def _order_monitoring_loop(self) -> None:
        """Monitor active orders for timeouts and fills."""
        while self.is_running:
            try:
                current_time = datetime.now()
                
                for order_id, order in list(self.active_orders.items()):
                    # Check for timeout
                    if order.status == OrderStatus.SUBMITTED:
                        time_since_submission = (current_time - order.submitted_at).total_seconds()
                        
                        if time_since_submission > self.order_timeout_seconds:
                            self.logger.warning(f"Order {order_id} timed out after {time_since_submission}s")
                            await self._cancel_order(order)
                            
                    # Check for stale pending orders
                    elif order.status == OrderStatus.PENDING:
                        time_since_creation = (current_time - order.created_at).total_seconds()
                        
                        if time_since_creation > 60:  # 1 minute
                            self.logger.warning(f"Pending order {order_id} expired")
                            order.status = OrderStatus.EXPIRED
                            self.order_history.append(order)
                            del self.active_orders[order_id]
                            
                await asyncio.sleep(1)  # Check every second
                
            except Exception as e:
                self.logger.error(f"Error in order monitoring loop: {e}")
                await asyncio.sleep(5)
                
    async def _performance_reporting_loop(self) -> None:
        """Periodically report execution performance metrics."""
        while self.is_running:
            try:
                await asyncio.sleep(300)  # Report every 5 minutes
                
                # Get slippage statistics
                slippage_stats = self.slippage_tracker.get_slippage_statistics(lookback_minutes=60)
                
                # Get execution quality score
                quality_score = self.slippage_tracker.get_execution_quality_score(lookback_minutes=30)
                
                # Check for alerts
                alerts = self.slippage_tracker.check_slippage_alerts(lookback_minutes=5)
                
                # Publish metrics
                metrics = {
                    "timestamp": int(time.time() * 1000),
                    "agent": self.name,
                    "total_orders": self.total_orders_executed,
                    "active_orders": len(self.active_orders),
                    "slippage_stats": slippage_stats,
                    "execution_quality": quality_score,
                    "alerts": alerts
                }
                
                await self._publish_metrics(metrics)
                
                # Log summary
                self.logger.info(
                    f"Execution Performance - Quality Score: {quality_score['grade']} ({quality_score['score']:.1f}/100), "
                    f"Avg Slippage: {slippage_stats['slippage']['mean_bps']:.2f}bps, "
                    f"Avg Latency: {slippage_stats['latency']['mean_ms']:.1f}ms"
                )
                
                # Handle alerts
                for alert in alerts:
                    self.logger.warning(f"ALERT: {alert['message']}")
                    
            except Exception as e:
                self.logger.error(f"Error in performance reporting: {e}")
                
    async def _get_current_market_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get current market data for a symbol."""
        try:
            # In production, this would fetch real market data
            # For now, return simulated data
            return {
                "symbol": symbol,
                "bid": 114500.0,
                "ask": 114510.0,
                "mid": 114505.0,
                "last": 114505.0,
                "volume": 1234.56,
                "volatility": 0.015  # 1.5%
            }
            
        except Exception as e:
            self.logger.error(f"Error fetching market data: {e}")
            return None
            
    def _calculate_order_quantity(self, signal: Dict[str, Any], market_data: Dict[str, Any]) -> float:
        """Calculate order quantity based on signal and position sizing."""
        # This would integrate with risk management
        position_size_pct = signal.get("position_size", 0.02)  # 2% default
        account_balance = 10000  # Would fetch from account
        
        position_value = account_balance * position_size_pct
        quantity = position_value / market_data["mid"]
        
        # Round to exchange precision
        return round(quantity, 6)
        
    async def _publish_metrics(self, metrics: Dict[str, Any]) -> None:
        """Publish execution metrics to Redis."""
        try:
            stream_data = {
                "metrics": json.dumps(metrics),
                "timestamp": str(metrics["timestamp"]),
                "agent": self.name
            }
            
            await self.redis_client.xadd("execution:metrics", stream_data, maxlen=1000)
            
        except Exception as e:
            self.logger.error(f"Error publishing metrics: {e}")
            
    async def _handle_cancel_request(self, data: Dict[str, Any]) -> None:
        """Handle order cancellation request."""
        order_id = data.get("order_id")
        if order_id in self.active_orders:
            await self._cancel_order(self.active_orders[order_id])
            
    async def _handle_modify_request(self, data: Dict[str, Any]) -> None:
        """Handle order modification request."""
        # Implement order modification logic
        pass
        
    async def get_execution_status(self) -> Dict[str, Any]:
        """Get detailed execution status."""
        return {
            "agent": self.name,
            "status": "healthy" if self.is_running else "stopped",
            "total_orders_executed": self.total_orders_executed,
            "active_orders": len(self.active_orders),
            "total_volume_traded": self.total_volume_traded,
            "avg_execution_latency_ms": self.avg_execution_latency,
            "avg_slippage_bps": self.avg_slippage,
            "slippage_tracker": {
                "records_count": len(self.slippage_tracker.slippage_records),
                "quality_score": self.slippage_tracker.get_execution_quality_score()
            }
        }