"""Execution Agent - Order management with <50ms latency target."""
import asyncio
import hashlib
import hmac
import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional
from urllib.parse import urlencode

import aiohttp


@dataclass
class OrderRequest:
    """Order request data structure."""
    symbol: str
    side: str  # "BUY" or "SELL"
    order_type: str  # "MARKET", "LIMIT", "STOP_MARKET"
    quantity: float
    price: Optional[float] = None
    time_in_force: str = "GTC"
    reduce_only: bool = False
    close_position: bool = False
    
    
@dataclass
class OrderResponse:
    """Order execution response."""
    order_id: str
    client_order_id: str
    symbol: str
    status: str
    side: str
    order_type: str
    quantity: float
    filled_quantity: float
    price: Optional[float]
    avg_fill_price: Optional[float]
    commission: float
    timestamp_ms: int
    execution_latency_ms: float


@dataclass 
class Position:
    """Position data structure."""
    symbol: str
    side: str  # "LONG" or "SHORT"
    size: float
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    leverage: float
    liquidation_price: Optional[float]
    margin: float


class ExecutionAgent:
    """Ultra-low latency order execution agent."""
    
    def __init__(self, api_key: str, api_secret: str, testnet: bool = True):
        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        
        if testnet:
            self.base_url = "https://testnet.binancefuture.com"
            self.ws_base_url = "wss://stream.binancefuture.com"
        else:
            self.base_url = "https://fapi.binance.com"
            self.ws_base_url = "wss://fstream.binance.com"
            
        self._session: Optional[aiohttp.ClientSession] = None
        self._listen_key: Optional[str] = None
        self._user_data_ws: Optional[object] = None
        
        # Order tracking
        self.pending_orders: Dict[str, OrderRequest] = {}
        self.positions: Dict[str, Position] = {}
        self.order_history: List[OrderResponse] = []
        
        # Performance tracking
        self.execution_stats = {
            "total_orders": 0,
            "avg_latency_ms": 0,
            "max_latency_ms": 0,
            "failed_orders": 0
        }
        
    async def start(self):
        """Initialize execution agent."""
        self._session = aiohttp.ClientSession()
        
        # Get listen key for user data stream
        await self._get_listen_key()
        
        # Start user data stream monitoring
        asyncio.create_task(self._user_data_stream())
        
    async def stop(self):
        """Cleanup execution agent."""
        if self._session:
            await self._session.close()
            
    async def execute_market_order(
        self, 
        symbol: str, 
        side: str, 
        quantity: float, 
        reduce_only: bool = False
    ) -> OrderResponse:
        """Execute market order with latency tracking."""
        start_time = time.perf_counter()
        
        order_request = OrderRequest(
            symbol=symbol,
            side=side,
            order_type="MARKET",
            quantity=quantity,
            reduce_only=reduce_only
        )
        
        try:
            # Generate client order ID
            client_order_id = self._generate_client_order_id()
            
            # Prepare order parameters
            params = {
                "symbol": symbol,
                "side": side,
                "type": "MARKET",
                "quantity": str(quantity),
                "newClientOrderId": client_order_id,
                "timestamp": str(int(time.time() * 1000))
            }
            
            if reduce_only:
                params["reduceOnly"] = "true"
                
            # Sign request
            signature = self._generate_signature(params)
            params["signature"] = signature
            
            # Execute order
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.post(
                f"{self.base_url}/fapi/v1/order",
                headers=headers,
                data=params
            ) as response:
                
                execution_latency = (time.perf_counter() - start_time) * 1000
                
                if response.status == 200:
                    order_data = await response.json()
                    
                    order_response = OrderResponse(
                        order_id=order_data["orderId"],
                        client_order_id=client_order_id,
                        symbol=symbol,
                        status=order_data["status"],
                        side=order_data["side"],
                        order_type=order_data["type"],
                        quantity=float(order_data["origQty"]),
                        filled_quantity=float(order_data["executedQty"]),
                        price=float(order_data["price"]) if order_data["price"] != "0" else None,
                        avg_fill_price=float(order_data["avgPrice"]) if order_data["avgPrice"] != "0" else None,
                        commission=0.0,  # Will be updated from user stream
                        timestamp_ms=int(time.time() * 1000),
                        execution_latency_ms=execution_latency
                    )
                    
                    # Update stats
                    self._update_execution_stats(execution_latency, success=True)
                    self.order_history.append(order_response)
                    
                    return order_response
                    
                else:
                    error_data = await response.json()
                    self._update_execution_stats(execution_latency, success=False)
                    
                    raise Exception(f"Order failed: {error_data}")
                    
        except Exception as e:
            execution_latency = (time.perf_counter() - start_time) * 1000
            self._update_execution_stats(execution_latency, success=False)
            raise e
            
    async def execute_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        time_in_force: str = "GTC"
    ) -> OrderResponse:
        """Execute limit order."""
        start_time = time.perf_counter()
        
        try:
            client_order_id = self._generate_client_order_id()
            
            params = {
                "symbol": symbol,
                "side": side,
                "type": "LIMIT",
                "timeInForce": time_in_force,
                "quantity": str(quantity),
                "price": str(price),
                "newClientOrderId": client_order_id,
                "timestamp": str(int(time.time() * 1000))
            }
            
            signature = self._generate_signature(params)
            params["signature"] = signature
            
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.post(
                f"{self.base_url}/fapi/v1/order",
                headers=headers,
                data=params
            ) as response:
                
                execution_latency = (time.perf_counter() - start_time) * 1000
                
                if response.status == 200:
                    order_data = await response.json()
                    
                    order_response = OrderResponse(
                        order_id=order_data["orderId"],
                        client_order_id=client_order_id,
                        symbol=symbol,
                        status=order_data["status"],
                        side=order_data["side"],
                        order_type=order_data["type"],
                        quantity=float(order_data["origQty"]),
                        filled_quantity=float(order_data["executedQty"]),
                        price=float(order_data["price"]),
                        avg_fill_price=float(order_data["avgPrice"]) if order_data["avgPrice"] != "0" else None,
                        commission=0.0,
                        timestamp_ms=int(time.time() * 1000),
                        execution_latency_ms=execution_latency
                    )
                    
                    # Track pending order
                    self.pending_orders[order_response.order_id] = OrderRequest(
                        symbol=symbol, side=side, order_type="LIMIT",
                        quantity=quantity, price=price, time_in_force=time_in_force
                    )
                    
                    self._update_execution_stats(execution_latency, success=True)
                    self.order_history.append(order_response)
                    
                    return order_response
                    
                else:
                    error_data = await response.json()
                    self._update_execution_stats(execution_latency, success=False)
                    raise Exception(f"Limit order failed: {error_data}")
                    
        except Exception as e:
            execution_latency = (time.perf_counter() - start_time) * 1000
            self._update_execution_stats(execution_latency, success=False)
            raise e
            
    async def cancel_order(self, symbol: str, order_id: str) -> bool:
        """Cancel pending order."""
        try:
            params = {
                "symbol": symbol,
                "orderId": order_id,
                "timestamp": str(int(time.time() * 1000))
            }
            
            signature = self._generate_signature(params)
            params["signature"] = signature
            
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.delete(
                f"{self.base_url}/fapi/v1/order",
                headers=headers,
                params=params
            ) as response:
                
                if response.status == 200:
                    # Remove from pending orders
                    self.pending_orders.pop(order_id, None)
                    return True
                else:
                    return False
                    
        except Exception:
            return False
            
    async def cancel_all_orders(self, symbol: str) -> int:
        """Cancel all pending orders for symbol."""
        try:
            params = {
                "symbol": symbol,
                "timestamp": str(int(time.time() * 1000))
            }
            
            signature = self._generate_signature(params)
            params["signature"] = signature
            
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.delete(
                f"{self.base_url}/fapi/v1/allOpenOrders",
                headers=headers,
                params=params
            ) as response:
                
                if response.status == 200:
                    data = await response.json()
                    
                    # Clear pending orders for this symbol
                    self.pending_orders = {
                        k: v for k, v in self.pending_orders.items() 
                        if v.symbol != symbol
                    }
                    
                    return len(data)
                else:
                    return 0
                    
        except Exception:
            return 0
            
    async def close_position(self, symbol: str, position_side: str) -> Optional[OrderResponse]:
        """Close entire position with market order."""
        position = self.positions.get(symbol)
        if not position or position.size == 0:
            return None
            
        # Determine order side (opposite of position)
        order_side = "SELL" if position.side == "LONG" else "BUY"
        
        return await self.execute_market_order(
            symbol=symbol,
            side=order_side,
            quantity=abs(position.size),
            reduce_only=True
        )
        
    async def get_positions(self) -> List[Position]:
        """Get current positions."""
        try:
            params = {
                "timestamp": str(int(time.time() * 1000))
            }
            
            signature = self._generate_signature(params)
            params["signature"] = signature
            
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.get(
                f"{self.base_url}/fapi/v2/positionRisk",
                headers=headers,
                params=params
            ) as response:
                
                if response.status == 200:
                    positions_data = await response.json()
                    
                    positions = []
                    for pos_data in positions_data:
                        if float(pos_data["positionAmt"]) != 0:
                            position = Position(
                                symbol=pos_data["symbol"],
                                side="LONG" if float(pos_data["positionAmt"]) > 0 else "SHORT",
                                size=abs(float(pos_data["positionAmt"])),
                                entry_price=float(pos_data["entryPrice"]),
                                mark_price=float(pos_data["markPrice"]),
                                unrealized_pnl=float(pos_data["unRealizedProfit"]),
                                leverage=float(pos_data["leverage"]),
                                liquidation_price=float(pos_data["liquidationPrice"]) if pos_data["liquidationPrice"] != "0" else None,
                                margin=float(pos_data["isolatedMargin"])
                            )
                            positions.append(position)
                            self.positions[position.symbol] = position
                            
                    return positions
                    
        except Exception as e:
            print(f"Error fetching positions: {e}")
            return []
            
    def _generate_client_order_id(self) -> str:
        """Generate unique client order ID."""
        timestamp = str(int(time.time() * 1000))
        return f"btc_agent_{timestamp}"
        
    def _generate_signature(self, params: Dict) -> str:
        """Generate HMAC SHA256 signature for Binance API."""
        query_string = urlencode(sorted(params.items()))
        return hmac.new(
            self.api_secret.encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
        
    def _update_execution_stats(self, latency_ms: float, success: bool):
        """Update execution performance statistics."""
        self.execution_stats["total_orders"] += 1
        
        if success:
            # Update average latency
            total_successful = self.execution_stats["total_orders"] - self.execution_stats["failed_orders"]
            current_avg = self.execution_stats["avg_latency_ms"]
            
            self.execution_stats["avg_latency_ms"] = (
                (current_avg * (total_successful - 1) + latency_ms) / total_successful
            )
            
            # Update max latency
            self.execution_stats["max_latency_ms"] = max(
                self.execution_stats["max_latency_ms"], latency_ms
            )
        else:
            self.execution_stats["failed_orders"] += 1
            
    async def _get_listen_key(self):
        """Get listen key for user data stream."""
        try:
            headers = {"X-MBX-APIKEY": self.api_key}
            
            async with self._session.post(
                f"{self.base_url}/fapi/v1/listenKey",
                headers=headers
            ) as response:
                
                if response.status == 200:
                    data = await response.json()
                    self._listen_key = data["listenKey"]
                    
        except Exception as e:
            print(f"Error getting listen key: {e}")
            
    async def _user_data_stream(self):
        """Monitor user data stream for order updates."""
        if not self._listen_key:
            return
            
        # This is a simplified version - in production you'd use websockets
        # and handle reconnections, keepalives, etc.
        pass
        
    def get_execution_stats(self) -> Dict:
        """Get execution performance statistics."""
        success_rate = 1.0 - (self.execution_stats["failed_orders"] / max(1, self.execution_stats["total_orders"]))
        
        return {
            **self.execution_stats,
            "success_rate": success_rate,
            "pending_orders_count": len(self.pending_orders),
            "active_positions_count": len([p for p in self.positions.values() if p.size > 0])
        }