"""Combined Binance WebSocket and REST API data streaming."""
import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional

import aiohttp
import redis.asyncio as redis
import websockets

logger = logging.getLogger(__name__)


@dataclass
class StreamMessage:
    stream: str
    data: Dict[str, Any]
    timestamp_ms: int
    latency_ms: float


class BinanceStreamConnector:
    """Combined Binance Futures WebSocket + REST data connector."""
    
    FUTURES_WS_BASE = "wss://fstream.binance.com/stream"
    FUTURES_REST_BASE = "https://fapi.binance.com"
    
    STREAMS = [
        "btcusdt@aggTrade",
        "btcusdt@depth20@100ms", 
        "btcusdt@kline_1m",
        "btcusdt@markPrice",
        "btcusdt@forceOrder"
    ]
    
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis_url = redis_url
        self._redis_client: Optional[redis.Redis] = None
        self._ws_task: Optional[asyncio.Task] = None
        self._rest_task: Optional[asyncio.Task] = None
        self._running = False
        
    async def start(self):
        """Start WebSocket and REST data streaming."""
        self._redis_client = redis.from_url(self.redis_url)
        self._running = True
        
        # Start WebSocket and REST tasks concurrently
        self._ws_task = asyncio.create_task(self._ws_stream_loop())
        self._rest_task = asyncio.create_task(self._rest_poll_loop())
        
        logger.info("Started Binance combined data streaming")
        
    async def stop(self):
        """Stop all streaming tasks."""
        self._running = False
        
        if self._ws_task:
            self._ws_task.cancel()
        if self._rest_task:
            self._rest_task.cancel()
            
        if self._redis_client:
            await self._redis_client.close()
            
        logger.info("Stopped Binance data streaming")
        
    async def _ws_stream_loop(self):
        """Main WebSocket streaming loop with auto-reconnection."""
        while self._running:
            try:
                await self._connect_and_stream()
            except Exception as e:
                logger.error(f"WebSocket error: {e}, reconnecting in 3s...")
                await asyncio.sleep(3)
                
    async def _connect_and_stream(self):
        """Connect to combined WebSocket stream."""
        ws_url = f"{self.FUTURES_WS_BASE}?streams=" + "/".join(self.STREAMS)
        
        async with websockets.connect(
            ws_url, 
            ping_interval=20,
            close_timeout=10
        ) as ws:
            logger.info("Connected to Binance WebSocket")
            
            async for message in ws:
                if not self._running:
                    break
                    
                try:
                    await self._process_ws_message(message)
                except Exception as e:
                    logger.error(f"Error processing WS message: {e}")
                    
    async def _process_ws_message(self, raw_message: str):
        """Process incoming WebSocket message."""
        arrival_time = time.time() * 1000
        
        try:
            msg_data = json.loads(raw_message)
            
            if "stream" not in msg_data or "data" not in msg_data:
                return
                
            stream_name = msg_data["stream"]
            data = msg_data["data"]
            
            # Calculate latency from exchange timestamp
            exchange_time = self._extract_timestamp(stream_name, data)
            latency_ms = arrival_time - exchange_time if exchange_time else 0
            
            # Alert on high latency
            if latency_ms > 300:
                logger.warning(f"High latency detected: {latency_ms:.1f}ms on {stream_name}")
            
            stream_msg = StreamMessage(
                stream=stream_name,
                data=data,
                timestamp_ms=int(arrival_time),
                latency_ms=latency_ms
            )
            
            # Push to Redis Streams
            await self._push_to_redis(stream_msg)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse WebSocket message: {e}")
            
    def _extract_timestamp(self, stream: str, data: Dict[str, Any]) -> Optional[float]:
        """Extract exchange timestamp from stream data."""
        timestamp_fields = {
            "aggTrade": "T",      # Trade time
            "depth": "T",         # Transaction time  
            "kline": "T",         # Close time
            "markPrice": "T",     # Event time
            "forceOrder": "T"     # Event time
        }
        
        for stream_type, field in timestamp_fields.items():
            if stream_type in stream and field in data:
                return float(data[field])
                
        return None
        
    async def _push_to_redis(self, msg: StreamMessage):
        """Push message to Redis Streams."""
        try:
            stream_key = f"binance:{msg.stream}"
            
            fields = {
                "data": json.dumps(msg.data),
                "timestamp_ms": str(msg.timestamp_ms),
                "latency_ms": f"{msg.latency_ms:.2f}"
            }
            
            await self._redis_client.xadd(stream_key, fields, maxlen=10000)
            
        except Exception as e:
            logger.error(f"Failed to push to Redis: {e}")
            
    async def _rest_poll_loop(self):
        """REST API polling loop for OI, funding rate etc."""
        while self._running:
            try:
                await self._fetch_rest_data()
                await asyncio.sleep(60)  # Poll every 60 seconds
            except Exception as e:
                logger.error(f"REST polling error: {e}")
                await asyncio.sleep(10)
                
    async def _fetch_rest_data(self):
        """Fetch REST API data (OpenInterest, FundingRate)."""
        async with aiohttp.ClientSession() as session:
            tasks = [
                self._fetch_open_interest(session),
                self._fetch_funding_rate(session)
            ]
            
            await asyncio.gather(*tasks, return_exceptions=True)
            
    async def _fetch_open_interest(self, session: aiohttp.ClientSession):
        """Fetch Open Interest data."""
        try:
            url = f"{self.FUTURES_REST_BASE}/fapi/v1/openInterest"
            params = {"symbol": "BTCUSDT"}
            
            async with session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    
                    stream_msg = StreamMessage(
                        stream="btcusdt@openInterest",
                        data=data,
                        timestamp_ms=int(time.time() * 1000),
                        latency_ms=0
                    )
                    
                    await self._push_to_redis(stream_msg)
                    
        except Exception as e:
            logger.error(f"Failed to fetch Open Interest: {e}")
            
    async def _fetch_funding_rate(self, session: aiohttp.ClientSession):
        """Fetch Funding Rate data."""
        try:
            url = f"{self.FUTURES_REST_BASE}/fapi/v1/fundingRate"
            params = {"symbol": "BTCUSDT", "limit": 1}
            
            async with session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    
                    stream_msg = StreamMessage(
                        stream="btcusdt@fundingRate", 
                        data=data,
                        timestamp_ms=int(time.time() * 1000),
                        latency_ms=0
                    )
                    
                    await self._push_to_redis(stream_msg)
                    
        except Exception as e:
            logger.error(f"Failed to fetch Funding Rate: {e}")
            

@asynccontextmanager
async def binance_stream_context(redis_url: str = "redis://localhost:6379") -> AsyncGenerator[BinanceStreamConnector, None]:
    """Context manager for Binance stream connector."""
    connector = BinanceStreamConnector(redis_url)
    try:
        await connector.start()
        yield connector
    finally:
        await connector.stop()