"""MacroDataAgent - Global macro-economic data collection using yfinance."""

import asyncio
import json
import time
import redis.asyncio as redis
import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta

from ..base_agent import BaseAgent


class MacroDataAgent(BaseAgent):
    """
    Macro-economic data collection agent for global financial indicators.
    
    Collects:
    - Currency pairs: DXY, USD/CNY, EUR/USD, GBP/USD
    - Fixed income: 3M Treasury, 10Y Treasury
    - Commodities: Gold (GLD), Silver (SLV)
    - Equity indices: S&P 500, NASDAQ-100
    - Volatility: VIX
    - Crypto correlations: Total crypto market cap
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("MacroData", config)
        self.redis_client = None
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        self.update_interval = self.config.get("update_interval_seconds", 180)  # 3분마다 업데이트
        
        # yfinance 심볼 매핑 (사용자 요청 항목들)
        self.symbols = {
            # 달러 관련 지표
            "dxy": "DX-Y.NYB",          # 달러 인덱스
            "usdcny": "CNY=X",          # 달러/위안화
            "eurusd": "EURUSD=X",       # 유로/달러 (달러/유로의 역수)
            "gbpusd": "GBPUSD=X",       # 파운드/달러 (달러/파운드의 역수)
            
            # 국채 수익률
            "treasury_3m": "^IRX",      # 3개월 미국 국채
            "treasury_10y": "^TNX",     # 10년 미국 국채
            
            # 금 가격
            "gold": "GC=F",             # 금 선물
            "gold_etf": "GLD",          # 금 ETF (백업)
            
            # 변동성 지표
            "vix": "^VIX",              # VIX 변동성 지수
            
            # 주요 지수
            "sp500": "^GSPC",           # S&P 500
            "nasdaq100": "^NDX",        # 나스닥 100
            
            # 추가 상관관계 지표들
            "bitcoin": "BTC-USD",       # 비트코인 (상관관계 분석용)
            "crude_oil": "CL=F",        # 원유 (리스크온/오프)
            "dollar_yen": "JPY=X",      # 달러/엔 (안전자산)
        }
        
        # 데이터 캐시
        self.latest_data = {}
        self.price_history = {symbol: [] for symbol in self.symbols.keys()}  # 상관관계 계산용
        self.correlation_matrix = {}
        self.last_correlation_update = 0
        
    async def start(self) -> None:
        """Initialize connections and start macro data collection."""
        try:
            # Setup Redis connection
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("MacroDataAgent connected to Redis")
            
            # Start data collection loops
            asyncio.create_task(self._collect_yfinance_data())
            asyncio.create_task(self._calculate_correlations())
            
            self.logger.info(f"MacroDataAgent started - monitoring {len(self.symbols)} indicators")
            
        except Exception as e:
            self.logger.error(f"Failed to start MacroDataAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("MacroDataAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process and normalize macro economic data."""
        try:
            timestamp = time.time()
            data["timestamp"] = timestamp
            data["source"] = "macro_data"
            
            # Add to Redis streams
            await self._publish_to_redis("macro:indicators", data)
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing macro data: {e}")
            return None
            
    async def _collect_yfinance_data(self) -> None:
        """yfinance로 거시경제 지표 수집 (간단하고 안정적)."""
        while self.is_running:
            try:
                start_time = time.time()
                collected_data = {}
                successful_updates = 0
                
                # 각 심볼별로 개별 수집 (더 안정적)
                for name, symbol in self.symbols.items():
                    try:
                        # yfinance Ticker 객체 생성
                        ticker = yf.Ticker(symbol)
                        
                        # 최근 2일 1시간 간격 데이터 (안정적)
                        hist = ticker.history(period="2d", interval="1h")
                        
                        if not hist.empty:
                            latest = hist.iloc[-1]
                            previous = hist.iloc[-2] if len(hist) > 1 else latest
                            
                            # 변화율 계산
                            price_change = latest['Close'] - previous['Close']
                            pct_change = (price_change / previous['Close']) * 100 if previous['Close'] != 0 else 0
                            
                            # 달러 관련 특별 처리 (EUR/USD -> USD/EUR 변환)
                            current_price = float(latest['Close'])
                            if name in ['eurusd', 'gbpusd']:  # 이미 USD base이므로 역수로 변환
                                current_price = 1 / current_price if current_price != 0 else 0
                                pct_change = -pct_change  # 역수이므로 방향 반전
                            
                            collected_data[name] = {
                                "symbol": symbol,
                                "price": current_price,
                                "change": float(price_change),
                                "pct_change": float(pct_change),
                                "volume": int(latest.get('Volume', 0)),
                                "timestamp": time.time(),
                                "market_status": "open" if abs(pct_change) > 0.01 else "stable"
                            }
                            
                            # 가격 히스토리 저장 (상관관계 계산용)
                            if len(self.price_history[name]) >= 100:  # 최대 100개 유지
                                self.price_history[name].pop(0)
                            self.price_history[name].append(current_price)
                            
                            successful_updates += 1
                            
                    except Exception as e:
                        self.logger.warning(f"Failed to fetch {name} ({symbol}): {e}")
                        continue
                        
                # 수집된 데이터 발행
                if collected_data:
                    # 추가 분석 정보 계산
                    analysis_data = self._calculate_market_analysis(collected_data)
                    
                    macro_update = {
                        "type": "macro_indicators",
                        "timestamp": time.time(),
                        "data": collected_data,
                        "analysis": analysis_data,
                        "collection_time_ms": (time.time() - start_time) * 1000,
                        "successful_symbols": successful_updates,
                        "total_symbols": len(self.symbols)
                    }
                    
                    await self.process(macro_update)
                    self.update_metric("macro_updates", 1)
                    self.update_metric("avg_collection_time_ms", (time.time() - start_time) * 1000)
                    
                    self.logger.info(f"📊 Updated {successful_updates}/{len(self.symbols)} macro indicators ({(time.time() - start_time)*1000:.1f}ms)")
                    
                # 다음 업데이트까지 대기
                await asyncio.sleep(self.update_interval)
                
            except Exception as e:
                self.logger.error(f"Error in macro data collection: {e}")
                await asyncio.sleep(60)  # 에러 시 1분 대기
                
    def _calculate_market_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """거시경제 지표 기반 간단한 시장 분석."""
        try:
            analysis = {
                "dollar_strength": "neutral",
                "risk_sentiment": "neutral", 
                "yield_curve": "neutral",
                "volatility_regime": "normal",
                "key_observations": []
            }
            
            # 달러 강도 분석
            dxy_change = data.get("dxy", {}).get("pct_change", 0)
            if dxy_change > 0.5:
                analysis["dollar_strength"] = "strong"
                analysis["key_observations"].append(f"DXY +{dxy_change:.2f}% - 달러 강세")
            elif dxy_change < -0.5:
                analysis["dollar_strength"] = "weak"
                analysis["key_observations"].append(f"DXY {dxy_change:.2f}% - 달러 약세")
                
            # 리스크 심리 분석 (VIX 기반)
            vix_level = data.get("vix", {}).get("price", 20)
            if vix_level > 30:
                analysis["risk_sentiment"] = "fear"
                analysis["volatility_regime"] = "high"
                analysis["key_observations"].append(f"VIX {vix_level:.1f} - 공포 상승")
            elif vix_level < 15:
                analysis["risk_sentiment"] = "greed"
                analysis["volatility_regime"] = "low" 
                analysis["key_observations"].append(f"VIX {vix_level:.1f} - 안정적 시장")
                
            # 금리 환경 분석
            treasury_3m = data.get("treasury_3m", {}).get("price", 0)
            treasury_10y = data.get("treasury_10y", {}).get("price", 0)
            if treasury_3m > 0 and treasury_10y > 0:
                yield_spread = treasury_10y - treasury_3m
                if yield_spread < 0:
                    analysis["yield_curve"] = "inverted"
                    analysis["key_observations"].append("수익률곡선 역전 - 경기침체 신호")
                elif yield_spread > 2.0:
                    analysis["yield_curve"] = "steep"
                    
            # 금 가격 분석 (안전자산 수요)
            gold_change = data.get("gold", {}).get("pct_change", 0)
            if gold_change > 1.0:
                analysis["key_observations"].append(f"금 +{gold_change:.1f}% - 안전자산 선호")
                
            return analysis
            
        except Exception as e:
            self.logger.warning(f"Market analysis calculation failed: {e}")
            return {"error": "analysis_failed"}
                
    async def _calculate_correlations(self) -> None:
        """BTC와 거시경제 지표간 상관관계 계산."""
        while self.is_running:
            try:
                # 30분마다 상관관계 계산
                await asyncio.sleep(1800)
                
                if not self.is_running:
                    break
                    
                # 충분한 데이터가 쌓였는지 확인
                btc_prices = self.price_history.get("bitcoin", [])
                if len(btc_prices) < 20:
                    continue
                    
                correlations = {}
                for indicator, prices in self.price_history.items():
                    if indicator == "bitcoin" or len(prices) < 20:
                        continue
                        
                    # 최근 20개 데이터포인트로 상관관계 계산
                    min_length = min(len(btc_prices), len(prices), 20)
                    btc_subset = btc_prices[-min_length:]
                    indicator_subset = prices[-min_length:]
                    
                    correlation = self._calculate_correlation(btc_subset, indicator_subset)
                    
                    if not np.isnan(correlation):
                        correlations[indicator] = {
                            "correlation": round(correlation, 3),
                            "strength": self._classify_correlation_strength(correlation),
                            "data_points": min_length
                        }
                
                if correlations:
                    correlation_update = {
                        "type": "macro_correlations",
                        "timestamp": time.time(),
                        "correlations": correlations,
                        "btc_price": btc_prices[-1] if btc_prices else 0
                    }
                    
                    await self.process(correlation_update)
                    
                    # 강한 상관관계 로깅
                    strong_corrs = {k: v for k, v in correlations.items() if abs(v['correlation']) > 0.5}
                    if strong_corrs:
                        self.logger.info(f"🔗 Strong correlations: {strong_corrs}")
                        
            except Exception as e:
                self.logger.error(f"Error calculating correlations: {e}")
                await asyncio.sleep(900)  # 15분 후 재시도
                
    def _calculate_correlation(self, series1: List[float], series2: List[float]) -> float:
        """Pearson 상관계수 계산."""
        try:
            return float(np.corrcoef(series1, series2)[0, 1])
        except:
            return 0.0
            
    def _classify_correlation_strength(self, correlation: float) -> str:
        """상관관계 강도 분류."""
        abs_corr = abs(correlation)
        if abs_corr >= 0.7:
            return "Very Strong"
        elif abs_corr >= 0.5:
            return "Strong" 
        elif abs_corr >= 0.3:
            return "Moderate"
        elif abs_corr >= 0.1:
            return "Weak"
        else:
            return "None"
            
    async def _publish_to_redis(self, stream: str, data: Dict[str, Any]) -> None:
        """Redis 스트림에 데이터 발행."""
        try:
            await self.redis_client.xadd(
                stream,
                {"data": json.dumps(data, default=str)},
                maxlen=5000  # 최근 5K 엔트리 유지
            )
        except Exception as e:
            self.logger.error(f"Redis 발행 실패 {stream}: {e}")
            
    def get_latest_indicators(self) -> Dict[str, Any]:
        """최신 거시경제 지표 반환."""
        return self.latest_data.copy()
        
    def get_symbols_info(self) -> Dict[str, str]:
        """모니터링 중인 심볼 정보 반환."""
        return {
            "dxy": "달러 인덱스",
            "usdcny": "달러/위안화",
            "eurusd": "달러/유로 (역산)",
            "gbpusd": "달러/파운드 (역산)", 
            "treasury_3m": "3개월 국채 수익률",
            "treasury_10y": "10년 국채 수익률",
            "gold": "금 가격",
            "vix": "VIX 변동성 지수",
            "sp500": "S&P 500",
            "nasdaq100": "나스닥 100",
            "bitcoin": "비트코인 (상관관계 분석용)"
        }