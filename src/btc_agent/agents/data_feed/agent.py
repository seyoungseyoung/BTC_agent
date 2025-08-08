"""DataFeedAgent - Real-time market data streaming."""

import asyncio
import json
import time
import websockets
import aiohttp
import redis.asyncio as redis
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..base_agent import BaseAgent


class DataFeedAgent(BaseAgent):
    """Real-time market data feed agent with multiple exchange support."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("DataFeed", config)
        self.redis_client = None
        self.websocket = None
        self.rest_session = None
        
        # Configuration
        self.symbol = self.config.get("symbol", "BTCUSDT")
        self.exchange = self.config.get("exchange", "binance")  # binance, upbit, krx
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        self.streams = self.config.get("streams", [
            "kline_1m", "aggTrade", "depth20", "markPrice", "forceOrder"
        ])
        
        # Performance tracking
        self.message_count = 0
        self.last_latency_check = time.perf_counter()
        
    async def start(self) -> None:
        """Initialize connections and start data streaming."""
        try:
            # Setup Redis connection
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("Redis connection established")
            
            # Setup REST session
            self.rest_session = aiohttp.ClientSession()
            
            # Start WebSocket connection based on exchange
            if self.exchange == "binance":
                await self._start_binance_streams()
            elif self.exchange == "upbit":
                await self._start_upbit_streams()
            elif self.exchange == "krx":
                await self._start_krx_streams()
                
        except Exception as e:
            self.logger.error(f"Failed to start DataFeedAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        if self.websocket:
            await self.websocket.close()
            
        if self.rest_session:
            await self.rest_session.close()
            
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("DataFeedAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process incoming market data."""
        try:
            # Add timestamp and latency tracking
            receive_time = time.perf_counter() * 1000
            data["receive_timestamp"] = receive_time
            
            # Calculate latency if timestamp available
            if "E" in data:  # Binance event time
                event_time = data["E"]
                latency = receive_time - event_time
                data["latency_ms"] = latency
                self.update_metric("avg_latency_ms", latency)
                
            # Route to appropriate stream in Redis
            stream_name = self._get_stream_name(data)
            if stream_name:
                await self._publish_to_redis(stream_name, data)
                
            self.message_count += 1
            self.update_metric("messages_processed", self.message_count)
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing data: {e}")
            return None
            
    async def _start_binance_streams(self) -> None:
        """Start Binance WebSocket streams."""
        # Combined stream URL
        stream_names = [
            f"{self.symbol.lower()}@kline_1m",
            f"{self.symbol.lower()}@aggTrade", 
            f"{self.symbol.lower()}@depth20@100ms",
            f"{self.symbol.lower()}@markPrice@1s",
            "!forceOrder@arr"
        ]
        
        stream_url = "wss://fstream.binance.com/stream?streams=" + "/".join(stream_names)
        
        async def message_handler():
            async with websockets.connect(stream_url) as websocket:
                self.websocket = websocket
                self.logger.info(f"Connected to Binance streams: {len(stream_names)} streams")
                
                async for message in websocket:
                    if not self.is_running:
                        break
                        
                    try:
                        data = json.loads(message)
                        await self.process(data)
                    except Exception as e:
                        self.logger.error(f"Error handling Binance message: {e}")
                        
        # Start REST API polling for additional data
        asyncio.create_task(self._poll_binance_rest_data())
        asyncio.create_task(message_handler())
        
    async def _start_upbit_streams(self) -> None:
        """Start Upbit WebSocket streams for KRW pairs."""
        # Upbit WebSocket for KRW coins
        upbit_url = "wss://api.upbit.com/websocket/v1"
        
        # Subscription message for 1-minute candles
        subscribe_msg = [
            {
                "ticket": "btc-agent-upbit"
            },
            {
                "type": "candle",
                "codes": ["KRW-BTC"],
                "unit": 1  # 1 minute
            },
            {
                "type": "ticker", 
                "codes": ["KRW-BTC"]
            },
            {
                "format": "SIMPLE"
            }
        ]
        
        async def upbit_handler():
            async with websockets.connect(upbit_url) as websocket:
                self.websocket = websocket
                await websocket.send(json.dumps(subscribe_msg))
                self.logger.info("Connected to Upbit KRW-BTC streams")
                
                async for message in websocket:
                    if not self.is_running:
                        break
                        
                    try:
                        # Upbit sends binary data
                        if isinstance(message, bytes):
                            data = json.loads(message.decode('utf-8'))
                        else:
                            data = json.loads(message)
                            
                        await self.process(data)
                    except Exception as e:
                        self.logger.error(f"Error handling Upbit message: {e}")
                        
        asyncio.create_task(upbit_handler())
        
    async def _start_krx_streams(self) -> None:
        """Start KRX market data streams (premium service required)."""
        # KRX market data would require premium subscription
        # For now, implement as REST API polling
        self.logger.warning("KRX streams require premium subscription - using REST fallback")
        asyncio.create_task(self._poll_krx_rest_data())
        
    async def _poll_binance_rest_data(self) -> None:
        """Poll Binance REST API for additional data."""
        base_url = "https://fapi.binance.com"
        
        while self.is_running:
            try:
                # Open Interest
                oi_url = f"{base_url}/fapi/v1/openInterest?symbol={self.symbol}"
                async with self.rest_session.get(oi_url) as response:
                    if response.status == 200:
                        oi_data = await response.json()
                        oi_data["stream_type"] = "openInterest"
                        await self._publish_to_redis("market:openinterest", oi_data)
                        
                # Funding Rate  
                funding_url = f"{base_url}/fapi/v1/fundingRate?symbol={self.symbol}&limit=1"
                async with self.rest_session.get(funding_url) as response:
                    if response.status == 200:
                        funding_data = await response.json()
                        if funding_data:
                            funding_data[0]["stream_type"] = "fundingRate"
                            await self._publish_to_redis("market:funding", funding_data[0])
                            
                await asyncio.sleep(60)  # Poll every minute
                
            except Exception as e:
                self.logger.error(f"Error polling Binance REST data: {e}")
                await asyncio.sleep(30)
                
    async def _poll_krx_rest_data(self) -> None:
        """Poll KRX data using pykrx library."""
        try:
            # This would require pykrx library
            # import pykrx
            self.logger.info("KRX data polling not implemented - requires pykrx library")
            
            while self.is_running:
                # Placeholder for KRX data fetching
                await asyncio.sleep(60)
                
        except Exception as e:
            self.logger.error(f"Error with KRX data: {e}")
            
    def _get_stream_name(self, data: Dict[str, Any]) -> Optional[str]:
        """Determine Redis stream name based on data type."""
        if "stream" in data:
            stream = data["stream"]
            if "kline" in stream:
                return "market:klines"
            elif "aggTrade" in stream:
                return "market:trades"
            elif "depth" in stream:
                return "market:depth"
            elif "markPrice" in stream:
                return "market:markprice"
            elif "forceOrder" in stream:
                return "market:liquidations"
                
        elif "stream_type" in data:
            return f"market:{data['stream_type']}"
            
        return "market:raw"
        
    async def _publish_to_redis(self, stream_name: str, data: Dict[str, Any]) -> None:
        """Publish data to Redis stream."""
        try:
            # Add metadata
            stream_data = {
                "data": json.dumps(data),
                "timestamp": str(int(time.time() * 1000)),
                "agent": self.name
            }
            
            await self.redis_client.xadd(stream_name, stream_data, maxlen=10000)
            
        except Exception as e:
            self.logger.error(f"Error publishing to Redis stream {stream_name}: {e}")
            
    async def get_health_status(self) -> Dict[str, Any]:
        """Get detailed health status."""
        current_time = time.perf_counter()
        uptime = current_time - self.last_latency_check
        
        return {
            "agent": self.name,
            "status": "healthy" if self.is_running else "stopped",
            "uptime_seconds": uptime,
            "messages_processed": self.message_count,
            "avg_latency_ms": self.metrics.get("avg_latency_ms", 0),
            "connected_streams": len(self.streams),
            "exchange": self.exchange,
            "symbol": self.symbol
        }