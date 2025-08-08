"""FeatureAgent - Ultra-fast technical feature computation using polars + vectorbt + ta-lib."""

import asyncio
import json
import time
import numpy as np
import polars as pl
import redis.asyncio as redis
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
import numba as nb

# Try to import optional high-performance libraries
try:
    import vectorbt as vbt
    HAS_VECTORBT = True
except ImportError:
    HAS_VECTORBT = False
    
try:
    import talib as ta
    HAS_TALIB = True
except ImportError:
    HAS_TALIB = False

from ..base_agent import BaseAgent


@nb.jit(nopython=True, cache=True)
def fast_ema_nb(prices: np.ndarray, period: int) -> np.ndarray:
    """Ultra-fast EMA calculation with numba."""
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
    
    return ema


@nb.jit(nopython=True, cache=True)
def fast_rsi_nb(prices: np.ndarray, period: int) -> np.ndarray:
    """Ultra-fast RSI calculation with numba."""
    n = len(prices)
    rsi = np.empty(n)
    rsi[:period] = 50.0
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    if len(gains) >= period - 1:
        avg_gain = np.mean(gains[:period-1])
        avg_loss = np.mean(losses[:period-1])
        
        for i in range(period, n):
            idx = i - 1
            avg_gain = (avg_gain * (period - 1) + max(0, deltas[idx])) / period
            avg_loss = (avg_loss * (period - 1) + max(0, -deltas[idx])) / period
            
            if avg_loss == 0:
                rsi[i] = 100
            else:
                rs = avg_gain / avg_loss
                rsi[i] = 100 - (100 / (1 + rs))
    
    return rsi


@nb.jit(nopython=True, cache=True)
def fast_atr_nb(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> np.ndarray:
    """Ultra-fast ATR calculation with numba."""
    n = len(closes)
    atr = np.empty(n)
    atr[:period] = np.nan
    
    # True Range calculation
    tr = np.empty(n-1)
    for i in range(1, n):
        hl = highs[i] - lows[i]
        hc = abs(highs[i] - closes[i-1])
        lc = abs(lows[i] - closes[i-1])
        tr[i-1] = max(hl, max(hc, lc))
    
    # ATR calculation using SMA for first value, then EMA
    if len(tr) >= period:
        atr[period] = np.mean(tr[:period])
        alpha = 1.0 / period
        
        for i in range(period + 1, n):
            atr[i] = alpha * tr[i-1] + (1 - alpha) * atr[i-1]
    
    return atr


class FeatureAgent(BaseAgent):
    """High-performance technical feature computation agent."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Feature", config)
        self.redis_client = None
        self.data_buffer = {}
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        self.buffer_size = self.config.get("buffer_size", 1000)
        self.feature_update_interval = self.config.get("update_interval_ms", 100)  # 100ms
        
        # Feature computation settings
        self.ema_periods = self.config.get("ema_periods", [9, 21, 50, 200])
        self.rsi_period = self.config.get("rsi_period", 14)
        self.atr_period = self.config.get("atr_period", 14)
        self.bb_period = self.config.get("bb_period", 20)
        self.bb_std = self.config.get("bb_std", 2.0)
        
        # Performance tracking
        self.features_computed = 0
        self.avg_computation_time = 0.0
        
        # Initialize data structures
        self.kline_df = pl.DataFrame()
        self.last_feature_update = 0
        
        # Macro economic data integration
        self.macro_data = {}
        self.macro_correlations = {}
        self.last_macro_update = 0
        
    async def start(self) -> None:
        """Initialize Redis connection and start feature computation loop."""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("FeatureAgent connected to Redis")
            
            # Start data consumption and feature computation
            asyncio.create_task(self._consume_market_data())
            asyncio.create_task(self._consume_macro_data())
            asyncio.create_task(self._feature_computation_loop())
            
        except Exception as e:
            self.logger.error(f"Failed to start FeatureAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("FeatureAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process market data and update internal buffers."""
        try:
            data_type = data.get("stream_type", "unknown")
            
            if data_type == "kline" or "kline" in str(data.get("stream", "")):
                await self._process_kline_data(data)
            elif data_type == "trade" or "aggTrade" in str(data.get("stream", "")):
                await self._process_trade_data(data)
            elif data_type == "depth":
                await self._process_depth_data(data)
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing market data: {e}")
            return None
            
    async def _consume_market_data(self) -> None:
        """Consume market data from Redis streams."""
        streams = ["market:klines", "market:trades", "market:depth"]
        
        while self.is_running:
            try:
                # Read from multiple streams
                result = await self.redis_client.xread(
                    {stream: "$" for stream in streams}, 
                    count=10, 
                    block=100
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        data = json.loads(fields[b"data"].decode())
                        await self.process(data)
                        
            except Exception as e:
                self.logger.error(f"Error consuming market data: {e}")
                await asyncio.sleep(1)
                
    async def _process_kline_data(self, data: Dict[str, Any]) -> None:
        """Process kline data and update DataFrame."""
        try:
            kline_data = data.get("data", {}).get("k", data.get("k", {}))
            
            if kline_data:
                # Extract OHLCV data
                new_row = {
                    "timestamp": int(kline_data.get("t", time.time() * 1000)),
                    "open": float(kline_data.get("o", 0)),
                    "high": float(kline_data.get("h", 0)),
                    "low": float(kline_data.get("l", 0)),
                    "close": float(kline_data.get("c", 0)),
                    "volume": float(kline_data.get("v", 0)),
                    "quote_volume": float(kline_data.get("q", 0)),
                    "trades": int(kline_data.get("n", 0))
                }
                
                # Update DataFrame efficiently
                new_df = pl.DataFrame([new_row])
                
                if self.kline_df.is_empty():
                    self.kline_df = new_df
                else:
                    # Append new data and keep only recent buffer_size rows
                    self.kline_df = pl.concat([self.kline_df, new_df]).tail(self.buffer_size)
                    
        except Exception as e:
            self.logger.error(f"Error processing kline data: {e}")
            
    async def _process_trade_data(self, data: Dict[str, Any]) -> None:
        """Process individual trade data for microstructure features."""
        # Can be used for order flow imbalance, trade size analysis, etc.
        pass
        
    async def _process_depth_data(self, data: Dict[str, Any]) -> None:
        """Process order book depth data."""
        # Can be used for order book imbalance features
        pass
        
    async def _consume_macro_data(self) -> None:
        """거시경제 데이터 스트림 소비."""
        while self.is_running:
            try:
                # macro:indicators 스트림에서 최신 데이터 읽기
                result = await self.redis_client.xread(
                    {"macro:indicators": "$"}, 
                    count=10, 
                    block=1000
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        try:
                            data = json.loads(dict(fields).get("data", "{}"))
                            
                            if data.get("type") == "macro_indicators":
                                # 거시경제 지표 업데이트
                                macro_data = data.get("data", {})
                                analysis = data.get("analysis", {})
                                
                                self.macro_data.update(macro_data)
                                self.last_macro_update = time.time()
                                
                                # 주요 지표 로깅
                                key_indicators = {}
                                for key in ["dxy", "vix", "gold", "treasury_10y", "sp500"]:
                                    if key in macro_data:
                                        price = macro_data[key].get("price", 0)
                                        change = macro_data[key].get("pct_change", 0)
                                        key_indicators[key] = f"{price:.2f} ({change:+.2f}%)"
                                        
                                if key_indicators:
                                    self.logger.debug(f"📊 Macro update: {key_indicators}")
                                    
                            elif data.get("type") == "macro_correlations":
                                # 상관관계 데이터 업데이트
                                self.macro_correlations = data.get("correlations", {})
                                
                        except Exception as e:
                            self.logger.warning(f"Error processing macro message: {e}")
                            
            except Exception as e:
                if self.is_running:
                    self.logger.error(f"Error consuming macro data: {e}")
                await asyncio.sleep(1)
        
    async def _feature_computation_loop(self) -> None:
        """Main feature computation loop."""
        while self.is_running:
            current_time = time.perf_counter() * 1000
            
            if (current_time - self.last_feature_update) >= self.feature_update_interval:
                await self._compute_and_publish_features()
                self.last_feature_update = current_time
                
            await asyncio.sleep(0.001)  # 1ms sleep to prevent CPU spinning
            
    async def _compute_and_publish_features(self) -> None:
        """Compute all technical features and publish to Redis."""
        if self.kline_df.is_empty() or len(self.kline_df) < 50:
            return
            
        start_time = time.perf_counter()
        
        try:
            features = await self._compute_all_features()
            
            if features:
                # Add metadata
                features.update({
                    "timestamp": int(time.time() * 1000),
                    "agent": self.name,
                    "data_points": len(self.kline_df),
                    "computation_time_ms": (time.perf_counter() - start_time) * 1000
                })
                
                # Publish to Redis
                await self._publish_features(features)
                
                # Update metrics
                self.features_computed += 1
                computation_time = (time.perf_counter() - start_time) * 1000
                self.avg_computation_time = (
                    (self.avg_computation_time * (self.features_computed - 1) + computation_time) 
                    / self.features_computed
                )
                self.update_metric("avg_computation_time_ms", self.avg_computation_time)
                self.update_metric("features_computed", self.features_computed)
                
        except Exception as e:
            self.logger.error(f"Error computing features: {e}")
            
    async def _compute_all_features(self) -> Optional[Dict[str, Any]]:
        """Compute all technical features using multiple libraries."""
        try:
            # Convert to numpy arrays for computation
            df_np = self.kline_df.to_numpy()
            closes = df_np[:, 4]  # close column
            highs = df_np[:, 2]   # high column  
            lows = df_np[:, 3]    # low column
            volumes = df_np[:, 5] # volume column
            
            if len(closes) < 50:
                return None
                
            features = {}
            
            # === PRICE-BASED FEATURES ===
            current_price = closes[-1]
            features["price"] = current_price
            
            # EMAs using numba (ultra-fast)
            for period in self.ema_periods:
                if len(closes) > period:
                    ema_values = fast_ema_nb(closes, period)
                    features[f"ema_{period}"] = ema_values[-1]
                    features[f"ema_{period}_slope"] = ema_values[-1] - ema_values[-5] if len(ema_values) > 5 else 0
            
            # RSI using numba
            if len(closes) > self.rsi_period:
                rsi_values = fast_rsi_nb(closes, self.rsi_period)
                features["rsi"] = rsi_values[-1]
                features["rsi_oversold"] = rsi_values[-1] < 30
                features["rsi_overbought"] = rsi_values[-1] > 70
                
            # ATR using numba
            if len(closes) > self.atr_period:
                atr_values = fast_atr_nb(highs, lows, closes, self.atr_period)
                features["atr"] = atr_values[-1]
                features["atr_pct"] = (atr_values[-1] / current_price) * 100
            
            # === TA-LIB FEATURES (if available) ===
            if HAS_TALIB and len(closes) > 50:
                # Bollinger Bands
                bb_upper, bb_middle, bb_lower = ta.BBANDS(closes, timeperiod=self.bb_period, nbdevup=self.bb_std, nbdevdn=self.bb_std)
                if not np.isnan(bb_upper[-1]):
                    features["bb_upper"] = bb_upper[-1]
                    features["bb_middle"] = bb_middle[-1]  
                    features["bb_lower"] = bb_lower[-1]
                    features["bb_position"] = (current_price - bb_lower[-1]) / (bb_upper[-1] - bb_lower[-1])
                    features["bb_squeeze"] = (bb_upper[-1] - bb_lower[-1]) / bb_middle[-1] < 0.1
                
                # MACD
                macd, macd_signal, macd_hist = ta.MACD(closes)
                if not np.isnan(macd[-1]):
                    features["macd"] = macd[-1]
                    features["macd_signal"] = macd_signal[-1]
                    features["macd_histogram"] = macd_hist[-1]
                    features["macd_bullish"] = macd[-1] > macd_signal[-1]
                
                # Stochastic
                stoch_k, stoch_d = ta.STOCH(highs, lows, closes)
                if not np.isnan(stoch_k[-1]):
                    features["stoch_k"] = stoch_k[-1]
                    features["stoch_d"] = stoch_d[-1]
                    features["stoch_oversold"] = stoch_k[-1] < 20
                    features["stoch_overbought"] = stoch_k[-1] > 80
                    
            # === VOLUME FEATURES ===
            volume_sma_20 = np.mean(volumes[-20:]) if len(volumes) >= 20 else np.mean(volumes)
            features["volume"] = volumes[-1]
            features["volume_ratio"] = volumes[-1] / volume_sma_20 if volume_sma_20 > 0 else 1.0
            features["volume_spike"] = features["volume_ratio"] > 2.0
            
            # Volume-weighted features
            if len(volumes) >= 20:
                vwap_20 = np.sum(closes[-20:] * volumes[-20:]) / np.sum(volumes[-20:])
                features["vwap_20"] = vwap_20
                features["price_vs_vwap"] = (current_price - vwap_20) / vwap_20
                
            # === VECTORBT FEATURES (if available) ===
            if HAS_VECTORBT and len(closes) > 100:
                try:
                    # Create vectorbt price series
                    price_series = closes[-100:]  # Use last 100 bars
                    
                    # Trend strength using vectorbt
                    returns = np.diff(price_series) / price_series[:-1]
                    trend_strength = np.std(returns) / np.mean(np.abs(returns)) if np.mean(np.abs(returns)) > 0 else 0
                    features["trend_strength"] = trend_strength
                    
                    # Momentum features
                    momentum_5 = (price_series[-1] - price_series[-6]) / price_series[-6] if len(price_series) > 5 else 0
                    momentum_20 = (price_series[-1] - price_series[-21]) / price_series[-21] if len(price_series) > 20 else 0
                    features["momentum_5"] = momentum_5
                    features["momentum_20"] = momentum_20
                    
                except Exception as e:
                    self.logger.debug(f"VectorBT feature computation error: {e}")
            
            # === MARKET MICROSTRUCTURE ===
            if len(closes) >= 10:
                # Price velocity (rate of change)
                price_velocity = (closes[-1] - closes[-6]) / 5 if len(closes) > 5 else 0  
                features["price_velocity"] = price_velocity
                
                # Volatility (rolling std)
                rolling_std = np.std(closes[-20:]) if len(closes) >= 20 else np.std(closes)
                features["volatility"] = rolling_std
                features["volatility_pct"] = (rolling_std / current_price) * 100
                
            # === REGIME DETECTION ===
            if len(closes) >= 50:
                # Market regime based on volatility and trend
                short_vol = np.std(closes[-10:])
                long_vol = np.std(closes[-30:]) 
                vol_regime = "high" if short_vol > long_vol * 1.5 else "low"
                features["volatility_regime"] = vol_regime
                
                # Trend regime
                ema_9_30 = fast_ema_nb(closes, 9)[-1] if len(closes) > 9 else current_price
                ema_21_30 = fast_ema_nb(closes, 21)[-1] if len(closes) > 21 else current_price
                trend_regime = "bullish" if ema_9_30 > ema_21_30 else "bearish"
                features["trend_regime"] = trend_regime
                
            # === MACRO ECONOMIC FEATURES ===
            if self.macro_data and (time.time() - self.last_macro_update) < 3600:  # 1시간 이내 데이터
                # 주요 거시경제 지표 추가
                macro_features = {}
                
                # 달러 강도 지표들
                if "dxy" in self.macro_data:
                    dxy_data = self.macro_data["dxy"]
                    macro_features["dxy_price"] = dxy_data.get("price", 0)
                    macro_features["dxy_change"] = dxy_data.get("pct_change", 0)
                    macro_features["dollar_strength"] = "strong" if dxy_data.get("pct_change", 0) > 0.5 else "weak" if dxy_data.get("pct_change", 0) < -0.5 else "neutral"
                
                # 리스크 지표 (VIX, 금)
                if "vix" in self.macro_data:
                    vix_data = self.macro_data["vix"]
                    vix_level = vix_data.get("price", 20)
                    macro_features["vix_level"] = vix_level
                    macro_features["risk_sentiment"] = "fear" if vix_level > 30 else "greed" if vix_level < 15 else "neutral"
                    
                if "gold" in self.macro_data:
                    gold_data = self.macro_data["gold"]
                    macro_features["gold_price"] = gold_data.get("price", 0)
                    macro_features["gold_change"] = gold_data.get("pct_change", 0)
                    macro_features["safe_haven_demand"] = gold_data.get("pct_change", 0) > 1.0
                
                # 주식 지수 (리스크온/오프 판단)
                if "sp500" in self.macro_data and "nasdaq100" in self.macro_data:
                    sp500_change = self.macro_data["sp500"].get("pct_change", 0)
                    nasdaq_change = self.macro_data["nasdaq100"].get("pct_change", 0)
                    macro_features["equity_momentum"] = (sp500_change + nasdaq_change) / 2
                    macro_features["risk_on"] = sp500_change > 1.0 and nasdaq_change > 1.0
                    
                # 금리 환경
                if "treasury_3m" in self.macro_data and "treasury_10y" in self.macro_data:
                    treasury_3m = self.macro_data["treasury_3m"].get("price", 0)
                    treasury_10y = self.macro_data["treasury_10y"].get("price", 0)
                    if treasury_3m > 0 and treasury_10y > 0:
                        yield_spread = treasury_10y - treasury_3m
                        macro_features["yield_spread"] = yield_spread
                        macro_features["yield_curve_inverted"] = yield_spread < 0
                        
                # 환율 영향 (BTC는 달러 기준)
                currency_strength = 0
                for currency in ["usdcny", "eurusd", "gbpusd"]:
                    if currency in self.macro_data:
                        change = self.macro_data[currency].get("pct_change", 0)
                        if currency == "usdcny":  # USD/CNY 상승 = 달러 강세
                            currency_strength += change
                        else:  # EUR/USD, GBP/USD 하락 = 달러 강세
                            currency_strength -= change
                            
                macro_features["currency_strength_score"] = currency_strength / 3  # 평균
                
                # 상관관계 정보 추가
                if self.macro_correlations:
                    for indicator, corr_data in self.macro_correlations.items():
                        if indicator in ["sp500", "gold", "dxy", "vix"]:  # 주요 지표들만
                            correlation = corr_data.get("correlation", 0)
                            macro_features[f"btc_{indicator}_correlation"] = correlation
                            macro_features[f"btc_{indicator}_corr_strength"] = corr_data.get("strength", "None")
                
                # 거시경제 종합 점수 (BTC에 호재/악재 판단)
                macro_score = 0
                if macro_features.get("risk_sentiment") == "greed":
                    macro_score += 1
                if macro_features.get("dollar_strength") == "weak": 
                    macro_score += 1  # 달러 약세는 BTC 호재
                if macro_features.get("risk_on", False):
                    macro_score += 1  # 리스크온 환경
                if not macro_features.get("yield_curve_inverted", False):
                    macro_score += 0.5  # 정상 수익률 곡선
                    
                macro_features["macro_sentiment_score"] = macro_score / 3.5  # 0-1 스케일
                macro_features["macro_bullish"] = macro_score > 2.0
                
                # 거시경제 features를 메인 features에 추가
                features.update(macro_features)
                features["macro_data_age_minutes"] = (time.time() - self.last_macro_update) / 60
                
            return features
            
        except Exception as e:
            self.logger.error(f"Error in feature computation: {e}")
            return None
            
    async def _publish_features(self, features: Dict[str, Any]) -> None:
        """Publish computed features to Redis."""
        try:
            # Publish to features stream
            stream_data = {
                "features": json.dumps(features),
                "timestamp": str(int(time.time() * 1000)),
                "agent": self.name
            }
            
            await self.redis_client.xadd("market:features", stream_data, maxlen=1000)
            
            # Also publish to a key for latest features (for quick access)
            await self.redis_client.set("latest:features", json.dumps(features), ex=300)  # 5min expiry
            
        except Exception as e:
            self.logger.error(f"Error publishing features: {e}")
            
    async def get_latest_features(self) -> Optional[Dict[str, Any]]:
        """Get the latest computed features."""
        try:
            features_json = await self.redis_client.get("latest:features")
            if features_json:
                return json.loads(features_json)
        except Exception as e:
            self.logger.error(f"Error retrieving latest features: {e}")
        return None
        
    async def get_health_status(self) -> Dict[str, Any]:
        """Get detailed health status."""
        return {
            "agent": self.name,
            "status": "healthy" if self.is_running else "stopped",
            "features_computed": self.features_computed,
            "avg_computation_time_ms": self.avg_computation_time,
            "buffer_size": len(self.kline_df),
            "has_talib": HAS_TALIB,
            "has_vectorbt": HAS_VECTORBT,
            "ema_periods": self.ema_periods,
            "update_interval_ms": self.feature_update_interval
        }