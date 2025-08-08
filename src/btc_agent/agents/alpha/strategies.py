"""Advanced Trading Strategies for 1-minute scalping."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime, timedelta
import asyncio

# Try to import ML libraries
try:
    from stable_baselines3 import PPO
    HAS_RL = True
except ImportError:
    HAS_RL = False


class BaseStrategy(ABC):
    """Base class for all trading strategies."""
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self.is_active = True
        self.performance_history = []
        
        # Macro economic filter settings
        self.use_macro_filter = config.get("use_macro_filter", True)
        self.macro_weight = config.get("macro_weight", 0.3)  # 30% 가중치
        
    @abstractmethod
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate trading signal based on features and market data."""
        pass
        
    def update_performance(self, pnl: float, success: bool) -> None:
        """Update strategy performance metrics."""
        self.performance_history.append({
            "timestamp": datetime.now(),
            "pnl": pnl,
            "success": success
        })
        
        # Keep only recent history
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-1000:]
            
    def get_performance_metrics(self) -> Dict[str, float]:
        """Get strategy performance metrics."""
        if not self.performance_history:
            return {"win_rate": 0.0, "avg_pnl": 0.0, "total_trades": 0}
            
        wins = sum(1 for trade in self.performance_history if trade["success"])
        total = len(self.performance_history)
        avg_pnl = np.mean([trade["pnl"] for trade in self.performance_history])
        
        return {
            "win_rate": wins / total,
            "avg_pnl": avg_pnl,
            "total_trades": total,
            "recent_performance": np.mean([trade["pnl"] for trade in self.performance_history[-10:]]) if total >= 10 else avg_pnl
        }
        
    def apply_macro_filter(self, signal: Dict[str, Any], features: Dict[str, Any]) -> Dict[str, Any]:
        """거시경제 지표 기반 신호 필터링 및 가중치 조정."""
        if not self.use_macro_filter or not signal:
            return signal
            
        original_confidence = signal.get("confidence", 0.5)
        macro_adjustment = 0.0
        
        # 거시경제 지표들 확인
        macro_bullish = features.get("macro_bullish", None)
        macro_sentiment_score = features.get("macro_sentiment_score", 0.5)
        risk_sentiment = features.get("risk_sentiment", "neutral")
        dollar_strength = features.get("dollar_strength", "neutral")
        
        # 거시경제 환경에 따른 조정
        if macro_bullish is not None:
            if signal["signal"] == "long" and macro_bullish:
                macro_adjustment += 0.2  # 상승장에서 롱 포지션 강화
            elif signal["signal"] == "short" and not macro_bullish:
                macro_adjustment += 0.1  # 하락장에서 숏 포지션 강화
            elif signal["signal"] == "long" and not macro_bullish:
                macro_adjustment -= 0.3  # 하락장에서 롱 포지션 약화
            elif signal["signal"] == "short" and macro_bullish:
                macro_adjustment -= 0.2  # 상승장에서 숏 포지션 약화
                
        # VIX 기반 조정 (변동성이 높을 때 더 보수적)
        if risk_sentiment == "fear":
            macro_adjustment -= 0.1  # 공포 상황에서 신호 약화
        elif risk_sentiment == "greed":
            macro_adjustment += 0.05  # 탐욕 상황에서 신호 약간 강화
            
        # 달러 강도 기반 조정 (BTC는 달러와 반대 상관관계)
        if dollar_strength == "strong" and signal["signal"] == "long":
            macro_adjustment -= 0.15  # 달러 강세 시 BTC 롱 약화
        elif dollar_strength == "weak" and signal["signal"] == "long":
            macro_adjustment += 0.15  # 달러 약세 시 BTC 롱 강화
            
        # 수익률 곡선 역전 시 보수적 접근
        if features.get("yield_curve_inverted", False):
            macro_adjustment -= 0.1
            
        # 전체 조정치 적용 (가중 평균)
        adjusted_confidence = (
            original_confidence * (1 - self.macro_weight) + 
            max(0, min(1, original_confidence + macro_adjustment)) * self.macro_weight
        )
        
        # 조정된 신호 반환
        adjusted_signal = signal.copy()
        adjusted_signal["confidence"] = adjusted_confidence
        adjusted_signal["macro_adjustment"] = macro_adjustment
        adjusted_signal["macro_factors"] = {
            "macro_bullish": macro_bullish,
            "risk_sentiment": risk_sentiment,
            "dollar_strength": dollar_strength,
            "yield_curve_inverted": features.get("yield_curve_inverted", False)
        }
        
        return adjusted_signal


class MicroTrendReversalStrategy(BaseStrategy):
    """S1: Micro-Trend Reversal - 9·21 EMA convergence + volume spike reversal entry."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("MicroTrendReversal", config)
        self.ema_convergence_threshold = self.config.get("convergence_threshold", 0.0005)  # 0.05%
        self.volume_spike_threshold = self.config.get("volume_spike", 2.0)
        self.exit_target_pct = self.config.get("exit_target", 0.003)  # 0.3%
        self.stop_loss_pct = self.config.get("stop_loss", 0.002)   # 0.2%
        self.max_hold_minutes = self.config.get("max_hold", 3)
        
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate micro-trend reversal signal."""
        try:
            # Get required features
            price = features.get("price", 0)
            ema_9 = features.get("ema_9", 0)
            ema_21 = features.get("ema_21", 0)
            volume_ratio = features.get("volume_ratio", 1)
            rsi = features.get("rsi", 50)
            
            if not all([price, ema_9, ema_21]):
                return None
                
            # Check EMA convergence
            ema_diff_pct = abs(ema_9 - ema_21) / price
            ema_converging = ema_diff_pct < self.ema_convergence_threshold
            
            # Check volume spike
            volume_spike = volume_ratio > self.volume_spike_threshold
            
            # Generate reversal signals
            signal = None
            confidence = 0.0
            
            # Long reversal: EMAs converging + volume spike + RSI not overbought
            if (ema_converging and volume_spike and rsi < 75 and 
                ema_9 > ema_21):  # Slight bullish bias
                signal = "long"
                confidence = min(0.85, 0.5 + (volume_ratio - 2.0) * 0.1 + (75 - rsi) * 0.005)
                
            # Short reversal: EMAs converging + volume spike + RSI not oversold  
            elif (ema_converging and volume_spike and rsi > 25 and
                  ema_9 < ema_21):  # Slight bearish bias
                signal = "short"
                confidence = min(0.85, 0.5 + (volume_ratio - 2.0) * 0.1 + (rsi - 25) * 0.005)
                
            if signal and confidence > 0.6:
                raw_signal = {
                    "strategy": self.name,
                    "signal": signal,
                    "confidence": confidence,
                    "entry_price": price,
                    "target_price": price * (1 + self.exit_target_pct) if signal == "long" else price * (1 - self.exit_target_pct),
                    "stop_price": price * (1 - self.stop_loss_pct) if signal == "long" else price * (1 + self.stop_loss_pct),
                    "max_hold_minutes": self.max_hold_minutes,
                    "reason": f"EMA convergence {ema_diff_pct:.4f}%, Vol spike {volume_ratio:.1f}x, RSI {rsi:.1f}",
                    "metadata": {
                        "ema_9": ema_9,
                        "ema_21": ema_21,
                        "volume_ratio": volume_ratio,
                        "rsi": rsi
                    }
                }
                
                # Apply macro economic filter
                return self.apply_macro_filter(raw_signal, features)
                
        except Exception as e:
            print(f"Error in MicroTrendReversalStrategy: {e}")
            
        return None


class ETFPairScalpingStrategy(BaseStrategy):
    """S2: ETF Pair Scalping - TQQQ↔SQQQ spread arbitrage (placeholder for crypto pairs)."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("ETFPairScalping", config)
        # For crypto, could be BTC/ETH spread or different exchange arbitrage
        self.spread_threshold = self.config.get("spread_threshold", 0.0005)  # 0.05%
        self.correlation_window = self.config.get("correlation_window", 20)
        
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate pair trading signal (adapted for crypto)."""
        try:
            # For BTC agent, this could monitor BTC vs major altcoins
            # or different exchange prices (if multi-exchange data available)
            
            price = features.get("price", 0)
            momentum_5 = features.get("momentum_5", 0)
            volatility = features.get("volatility", 0)
            
            # Placeholder logic - would need paired asset data
            # This could monitor BTC dominance or BTC/ETH ratio
            btc_dominance = market_data.get("btc_dominance", 50)  # Would need to fetch this
            
            # Signal generation based on relative strength
            if abs(momentum_5) > 0.005 and volatility > 0:  # 0.5% momentum threshold
                if momentum_5 > 0 and btc_dominance < 45:  # BTC gaining, dominance low
                    return {
                        "strategy": self.name,
                        "signal": "long",
                        "confidence": 0.7,
                        "entry_price": price,
                        "reason": f"Momentum {momentum_5:.3f}%, BTC dom {btc_dominance:.1f}%",
                        "metadata": {"momentum": momentum_5, "btc_dominance": btc_dominance}
                    }
                elif momentum_5 < 0 and btc_dominance > 55:  # BTC losing, dominance high
                    return {
                        "strategy": self.name,
                        "signal": "short", 
                        "confidence": 0.7,
                        "entry_price": price,
                        "reason": f"Momentum {momentum_5:.3f}%, BTC dom {btc_dominance:.1f}%",
                        "metadata": {"momentum": momentum_5, "btc_dominance": btc_dominance}
                    }
                    
        except Exception as e:
            print(f"Error in ETFPairScalpingStrategy: {e}")
            
        return None


class OrderBookImbalanceStrategy(BaseStrategy):
    """S3: Order Book Imbalance ML - Analyze L2 depth for imbalance patterns."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("OrderBookImbalance", config)
        self.imbalance_threshold = self.config.get("imbalance_threshold", 0.3)
        self.depth_levels = self.config.get("depth_levels", 10)
        self.ml_model = None  # Placeholder for CNN model
        
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate signal based on order book imbalance."""
        try:
            # Would require order book depth data
            order_book = market_data.get("depth", {})
            bids = order_book.get("bids", [])
            asks = order_book.get("asks", [])
            
            if len(bids) < 5 or len(asks) < 5:
                return None
                
            # Calculate order book imbalance
            bid_volume = sum(float(bid[1]) for bid in bids[:self.depth_levels])
            ask_volume = sum(float(ask[1]) for ask in asks[:self.depth_levels])
            
            if bid_volume + ask_volume == 0:
                return None
                
            imbalance_score = (bid_volume - ask_volume) / (bid_volume + ask_volume)
            
            # Generate signals based on imbalance
            if imbalance_score > self.imbalance_threshold:
                return {
                    "strategy": self.name,
                    "signal": "long",
                    "confidence": min(0.8, abs(imbalance_score)),
                    "entry_price": features.get("price", 0),
                    "reason": f"Bid imbalance {imbalance_score:.3f}",
                    "metadata": {
                        "imbalance_score": imbalance_score,
                        "bid_volume": bid_volume,
                        "ask_volume": ask_volume
                    }
                }
            elif imbalance_score < -self.imbalance_threshold:
                return {
                    "strategy": self.name,
                    "signal": "short",
                    "confidence": min(0.8, abs(imbalance_score)),
                    "entry_price": features.get("price", 0),
                    "reason": f"Ask imbalance {imbalance_score:.3f}",
                    "metadata": {
                        "imbalance_score": imbalance_score,
                        "bid_volume": bid_volume,
                        "ask_volume": ask_volume
                    }
                }
                
        except Exception as e:
            print(f"Error in OrderBookImbalanceStrategy: {e}")
            
        return None


class NewsShockFilterStrategy(BaseStrategy):
    """S4: News Shock Filter - Detect high volatility periods and trade accordingly."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("NewsShockFilter", config)
        self.volatility_spike_threshold = self.config.get("vol_spike_threshold", 2.0)
        self.news_cooldown_minutes = self.config.get("cooldown_minutes", 5)
        self.last_news_event = None
        
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Generate signals during/after news events."""
        try:
            current_vol = features.get("volatility_pct", 0)
            vol_regime = features.get("volatility_regime", "low")
            price_velocity = features.get("price_velocity", 0)
            
            # Detect volatility spikes (potential news events)
            vol_spike = vol_regime == "high" and current_vol > self.volatility_spike_threshold
            
            current_time = datetime.now()
            
            # Check if we're in cooldown period
            if (self.last_news_event and 
                (current_time - self.last_news_event).seconds < self.news_cooldown_minutes * 60):
                return None
                
            # Trade on volatility expansion
            if vol_spike and abs(price_velocity) > 0.001:  # 0.1% price velocity
                
                if price_velocity > 0:  # Upward momentum during vol spike
                    signal_type = "long"
                else:  # Downward momentum during vol spike
                    signal_type = "short"
                    
                self.last_news_event = current_time
                
                return {
                    "strategy": self.name,
                    "signal": signal_type,
                    "confidence": 0.75,
                    "entry_price": features.get("price", 0),
                    "reason": f"Vol spike {current_vol:.2f}%, velocity {price_velocity:.4f}",
                    "metadata": {
                        "volatility_pct": current_vol,
                        "price_velocity": price_velocity,
                        "vol_regime": vol_regime
                    }
                }
                
        except Exception as e:
            print(f"Error in NewsShockFilterStrategy: {e}")
            
        return None


class RLSizerStrategy(BaseStrategy):
    """S5: RL Position Sizer - Dynamic position sizing based on recent performance."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("RLSizer", config)
        self.base_size = self.config.get("base_size", 1.0)
        self.max_consecutive_losses = self.config.get("max_losses", 3)
        self.size_reduction_factor = self.config.get("reduction_factor", 0.5)
        self.size_increase_factor = self.config.get("increase_factor", 1.2)
        
        self.consecutive_losses = 0
        self.consecutive_wins = 0
        self.current_position_multiplier = 1.0
        
        # RL model placeholder
        self.rl_model = None
        if HAS_RL:
            # Initialize PPO model for position sizing
            # This would be trained separately
            pass
            
    async def generate_signal(self, features: Dict[str, Any], market_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """This strategy modifies position sizes rather than generating signals."""
        # This strategy would be called by AlphaAgent to modify position sizes
        # of other strategies' signals
        return None
        
    def calculate_position_size(self, base_signal: Dict[str, Any], account_balance: float) -> float:
        """Calculate optimal position size based on recent performance."""
        try:
            base_confidence = base_signal.get("confidence", 0.5)
            
            # Adjust based on consecutive losses/wins
            if self.consecutive_losses >= self.max_consecutive_losses:
                size_multiplier = self.size_reduction_factor
            elif self.consecutive_wins >= 3:
                size_multiplier = min(2.0, self.size_increase_factor)
            else:
                size_multiplier = 1.0
                
            # Factor in signal confidence
            confidence_multiplier = 0.5 + (base_confidence * 0.5)
            
            # Calculate final position size
            position_size = (
                account_balance * self.base_size * size_multiplier * 
                confidence_multiplier * self.current_position_multiplier
            )
            
            return max(0.01, min(0.1, position_size / account_balance))  # 1% to 10% of balance
            
        except Exception as e:
            print(f"Error calculating position size: {e}")
            return 0.01  # Conservative fallback
            
    def update_trade_result(self, success: bool, pnl: float) -> None:
        """Update consecutive win/loss counters."""
        if success:
            self.consecutive_wins += 1
            self.consecutive_losses = 0
            # Gradually increase position multiplier on wins
            self.current_position_multiplier = min(1.5, self.current_position_multiplier * 1.05)
        else:
            self.consecutive_losses += 1
            self.consecutive_wins = 0
            # Reduce position multiplier on losses
            self.current_position_multiplier = max(0.3, self.current_position_multiplier * 0.9)
            
        # Update parent performance tracking
        self.update_performance(pnl, success)