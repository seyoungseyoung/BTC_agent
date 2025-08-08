"""Alpha Agent - Core signal generation strategies."""
import time
from typing import Dict, List, Optional

from .meta_bandit_agent import Signal


class AlphaAgent:
    """Core alpha generation agent with multiple strategies."""
    
    def __init__(self):
        self.last_signal_time = 0
        self.min_signal_interval_ms = 1000  # Min 1s between signals
        
    def generate_signal(self, strategy_id: str, features: Dict) -> Optional[Signal]:
        """Generate trading signal using specified strategy."""
        current_time = int(time.time() * 1000)
        
        # Rate limiting
        if current_time - self.last_signal_time < self.min_signal_interval_ms:
            return None
            
        signal = None
        
        if strategy_id == "vwap_momentum":
            signal = self._vwap_momentum_strategy(features)
        elif strategy_id == "ema_crossover":
            signal = self._ema_crossover_strategy(features)
        elif strategy_id == "bollinger_mean_revert":
            signal = self._bollinger_mean_revert_strategy(features)
        elif strategy_id == "rsi_oversold":
            signal = self._rsi_oversold_strategy(features)
        elif strategy_id == "breakout_volume":
            signal = self._breakout_volume_strategy(features)
            
        if signal:
            signal.strategy_id = strategy_id
            signal.timestamp_ms = current_time
            signal.features = features.copy()
            self.last_signal_time = current_time
            
        return signal
        
    def _vwap_momentum_strategy(self, features: Dict) -> Optional[Signal]:
        """VWAP-based momentum strategy."""
        current_price = features.get("current_price")
        vwap_9 = features.get("vwap_9")
        vwap_21 = features.get("vwap_21")
        volume_ratio = features.get("volume_ratio", 1.0)
        
        if not all([current_price, vwap_9, vwap_21]):
            return None
            
        # Signal conditions
        price_above_vwap9 = current_price > vwap_9
        price_above_vwap21 = current_price > vwap_21
        vwap9_above_vwap21 = vwap_9 > vwap_21
        high_volume = volume_ratio > 1.2
        
        if price_above_vwap9 and price_above_vwap21 and vwap9_above_vwap21 and high_volume:
            confidence = min(0.8, 0.5 + (volume_ratio - 1.0) * 0.3)
            return Signal(
                strategy_id="",  # Will be set by caller
                signal_type="long",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,  # Will be set by caller
                features={},     # Will be set by caller
                reason=f"VWAP momentum: price={current_price:.2f} > vwap9={vwap_9:.2f} > vwap21={vwap_21:.2f}, vol_ratio={volume_ratio:.2f}"
            )
            
        elif not price_above_vwap9 and not price_above_vwap21 and not vwap9_above_vwap21 and high_volume:
            confidence = min(0.8, 0.5 + (volume_ratio - 1.0) * 0.3)
            return Signal(
                strategy_id="",
                signal_type="short",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"VWAP momentum: price={current_price:.2f} < vwap9={vwap_9:.2f} < vwap21={vwap_21:.2f}, vol_ratio={volume_ratio:.2f}"
            )
            
        return None
        
    def _ema_crossover_strategy(self, features: Dict) -> Optional[Signal]:
        """EMA crossover strategy."""
        ema_9 = features.get("ema_9")
        ema_21 = features.get("ema_21")
        ema_50 = features.get("ema_50")
        current_price = features.get("current_price")
        
        if not all([ema_9, ema_21, ema_50, current_price]):
            return None
            
        # Golden cross conditions
        if ema_9 > ema_21 > ema_50 and current_price > ema_9:
            confidence = 0.7
            return Signal(
                strategy_id="",
                signal_type="long",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"EMA golden cross: ema9={ema_9:.2f} > ema21={ema_21:.2f} > ema50={ema_50:.2f}"
            )
            
        # Death cross conditions  
        elif ema_9 < ema_21 < ema_50 and current_price < ema_9:
            confidence = 0.7
            return Signal(
                strategy_id="",
                signal_type="short",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"EMA death cross: ema9={ema_9:.2f} < ema21={ema_21:.2f} < ema50={ema_50:.2f}"
            )
            
        return None
        
    def _bollinger_mean_revert_strategy(self, features: Dict) -> Optional[Signal]:
        """Bollinger Bands mean reversion strategy."""
        bb_position = features.get("bb_position")
        bb_upper = features.get("bb_upper")
        bb_lower = features.get("bb_lower")
        current_price = features.get("current_price")
        rsi_14 = features.get("rsi_14")
        
        if not all([bb_position, bb_upper, bb_lower, current_price]):
            return None
            
        # Oversold - buy signal
        if bb_position < 0.1 and (rsi_14 is None or rsi_14 < 35):
            confidence = 0.6 + (0.1 - bb_position) * 2  # Higher confidence at extreme positions
            return Signal(
                strategy_id="",
                signal_type="long",
                confidence=min(confidence, 0.9),
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"BB mean revert: oversold bb_pos={bb_position:.3f}, rsi={rsi_14:.1f}"
            )
            
        # Overbought - sell signal
        elif bb_position > 0.9 and (rsi_14 is None or rsi_14 > 65):
            confidence = 0.6 + (bb_position - 0.9) * 2
            return Signal(
                strategy_id="",
                signal_type="short",
                confidence=min(confidence, 0.9),
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"BB mean revert: overbought bb_pos={bb_position:.3f}, rsi={rsi_14:.1f}"
            )
            
        return None
        
    def _rsi_oversold_strategy(self, features: Dict) -> Optional[Signal]:
        """RSI-based oversold/overbought strategy."""
        rsi_14 = features.get("rsi_14")
        current_price = features.get("current_price")
        bb_position = features.get("bb_position", 0.5)
        
        if not rsi_14 or not current_price:
            return None
            
        # Oversold condition
        if rsi_14 < 25:
            # Higher confidence if also near BB lower band
            confidence = 0.6 + (25 - rsi_14) * 0.02
            if bb_position < 0.3:
                confidence += 0.1
                
            return Signal(
                strategy_id="",
                signal_type="long",
                confidence=min(confidence, 0.9),
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"RSI oversold: rsi={rsi_14:.1f}, bb_pos={bb_position:.3f}"
            )
            
        # Overbought condition
        elif rsi_14 > 75:
            confidence = 0.6 + (rsi_14 - 75) * 0.02
            if bb_position > 0.7:
                confidence += 0.1
                
            return Signal(
                strategy_id="",
                signal_type="short",
                confidence=min(confidence, 0.9),
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"RSI overbought: rsi={rsi_14:.1f}, bb_pos={bb_position:.3f}"
            )
            
        return None
        
    def _breakout_volume_strategy(self, features: Dict) -> Optional[Signal]:
        """Volume-confirmed breakout strategy."""
        current_price = features.get("current_price")
        bb_upper = features.get("bb_upper")
        bb_lower = features.get("bb_lower")
        volume_ratio = features.get("volume_ratio", 1.0)
        price_change_5m = features.get("price_change_5m", 0)
        atr_14 = features.get("atr_14")
        
        if not all([current_price, bb_upper, bb_lower, atr_14]):
            return None
            
        # Upward breakout
        if (current_price > bb_upper and 
            volume_ratio > 2.0 and 
            price_change_5m > atr_14 * 0.5):
            
            confidence = min(0.8, 0.4 + (volume_ratio - 2.0) * 0.1 + min(price_change_5m / atr_14, 0.3))
            
            return Signal(
                strategy_id="",
                signal_type="long",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"Upward breakout: price={current_price:.2f} > bb_upper={bb_upper:.2f}, vol_ratio={volume_ratio:.2f}, price_chg={price_change_5m:.4f}"
            )
            
        # Downward breakout
        elif (current_price < bb_lower and 
              volume_ratio > 2.0 and 
              price_change_5m < -atr_14 * 0.5):
            
            confidence = min(0.8, 0.4 + (volume_ratio - 2.0) * 0.1 + min(abs(price_change_5m) / atr_14, 0.3))
            
            return Signal(
                strategy_id="",
                signal_type="short",
                confidence=confidence,
                price=current_price,
                timestamp_ms=0,
                features={},
                reason=f"Downward breakout: price={current_price:.2f} < bb_lower={bb_lower:.2f}, vol_ratio={volume_ratio:.2f}, price_chg={price_change_5m:.4f}"
            )
            
        return None