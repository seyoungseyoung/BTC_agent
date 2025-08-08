"""Risk management agent with real-time position monitoring."""
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class RiskLimits:
    """Risk management limits configuration."""
    max_position_size: float = 0.1  # 10% of portfolio per position
    max_daily_loss: float = -0.02   # 2% daily loss limit
    max_drawdown: float = -0.05     # 5% max drawdown
    min_distance_from_liquidation: float = 0.3  # 30% buffer from liquidation
    max_leverage: float = 10.0
    max_open_positions: int = 3
    
    # Market regime limits
    max_oi_increase_rate: float = 0.08  # 8% OI increase per minute
    max_liquidations_per_minute: int = 3
    high_funding_threshold: float = 0.01  # 1% 8h funding rate


@dataclass
class PositionRisk:
    """Risk metrics for a position."""
    position_id: str
    symbol: str
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    liquidation_price: Optional[float]
    distance_to_liquidation_pct: Optional[float]
    time_in_position_ms: int
    risk_score: float  # 0-100, higher = riskier


class RiskAgent:
    """Real-time risk management and position monitoring."""
    
    def __init__(self, risk_limits: Optional[RiskLimits] = None):
        self.limits = risk_limits or RiskLimits()
        self.positions: Dict[str, Dict] = {}
        self.daily_pnl_history: List[Tuple[int, float]] = []  # (timestamp, pnl)
        self.liquidation_events: List[Tuple[int, Dict]] = []  # Recent liquidations
        self.oi_history: List[Tuple[int, float]] = []  # (timestamp, open_interest)
        self.funding_rate_history: List[Tuple[int, float]] = []
        
        self._last_risk_check = 0
        self._emergency_mode = False
        
    def evaluate_new_position_risk(
        self, 
        signal_type: str, 
        size: float, 
        entry_price: float,
        current_features: Dict
    ) -> Tuple[bool, float, str]:
        """Evaluate if new position meets risk criteria.
        
        Returns:
            (allowed, adjusted_size, reason)
        """
        # Basic position count check
        if len(self.positions) >= self.limits.max_open_positions:
            return False, 0.0, f"Max positions limit ({self.limits.max_open_positions}) reached"
            
        # Position size check
        if abs(size) > self.limits.max_position_size:
            adjusted_size = np.sign(size) * self.limits.max_position_size
            reason = f"Position size adjusted from {size:.4f} to {adjusted_size:.4f}"
        else:
            adjusted_size = size
            reason = "Position size approved"
            
        # Market regime checks
        risk_blocked, regime_reason = self._check_market_regime_risk(current_features)
        if risk_blocked:
            return False, 0.0, f"Market regime risk: {regime_reason}"
            
        # Portfolio heat check
        portfolio_risk = self._calculate_portfolio_risk()
        if portfolio_risk > 0.8:  # High portfolio risk
            adjusted_size *= 0.5  # Reduce position size
            reason += f" | Portfolio risk high ({portfolio_risk:.2f}), size halved"
            
        # Daily loss check
        daily_pnl = self._get_daily_pnl()
        if daily_pnl < self.limits.max_daily_loss:
            return False, 0.0, f"Daily loss limit exceeded: {daily_pnl:.3f} < {self.limits.max_daily_loss:.3f}"
            
        return True, adjusted_size, reason
        
    def _check_market_regime_risk(self, features: Dict) -> Tuple[bool, str]:
        """Check if market conditions are too risky for new positions."""
        current_time = int(time.time() * 1000)
        
        # Check Open Interest spike
        current_oi = features.get("open_interest")
        if current_oi and self.oi_history:
            # Calculate 1-minute OI change rate
            recent_oi = [oi for ts, oi in self.oi_history if current_time - ts < 60000]
            if len(recent_oi) >= 2:
                oi_change_rate = (current_oi - recent_oi[0]) / recent_oi[0]
                if abs(oi_change_rate) > self.limits.max_oi_increase_rate:
                    return True, f"OI spike detected: {oi_change_rate:.3f} > {self.limits.max_oi_increase_rate:.3f}"
                    
        # Check liquidation events
        recent_liquidations = [
            liq for ts, liq in self.liquidation_events 
            if current_time - ts < 60000
        ]
        if len(recent_liquidations) > self.limits.max_liquidations_per_minute:
            return True, f"High liquidation activity: {len(recent_liquidations)} events/min"
            
        # Check funding rate extremes
        if self.funding_rate_history:
            latest_funding = self.funding_rate_history[-1][1]
            if abs(latest_funding) > self.limits.high_funding_threshold:
                return True, f"Extreme funding rate: {latest_funding:.4f}"
                
        return False, "Market regime OK"
        
    def update_position(self, position_id: str, position_data: Dict):
        """Update position data and recalculate risk."""
        self.positions[position_id] = {
            **position_data,
            "last_updated": int(time.time() * 1000)
        }
        
    def check_position_risks(self, current_prices: Dict[str, float]) -> List[Tuple[str, str, Dict]]:
        """Check all positions for risk violations.
        
        Returns:
            List of (position_id, action, details) tuples
            Actions: "close_immediately", "reduce_size", "warning"
        """
        risk_actions = []
        current_time = int(time.time() * 1000)
        
        for position_id, pos_data in self.positions.items():
            symbol = pos_data.get("symbol", "BTCUSDT")
            current_price = current_prices.get(symbol, pos_data.get("entry_price", 0))
            
            if current_price == 0:
                continue
                
            position_risk = self._calculate_position_risk(position_id, pos_data, current_price)
            
            # Liquidation distance check
            if (position_risk.distance_to_liquidation_pct is not None and 
                position_risk.distance_to_liquidation_pct < self.limits.min_distance_from_liquidation):
                
                risk_actions.append((
                    position_id,
                    "close_immediately",
                    {
                        "reason": "Too close to liquidation",
                        "distance_pct": position_risk.distance_to_liquidation_pct,
                        "liquidation_price": position_risk.liquidation_price
                    }
                ))
                continue
                
            # Large unrealized loss check
            if position_risk.unrealized_pnl_pct < -0.05:  # 5% loss
                if position_risk.unrealized_pnl_pct < -0.10:  # 10% loss - close immediately
                    risk_actions.append((
                        position_id,
                        "close_immediately", 
                        {
                            "reason": "Excessive unrealized loss",
                            "pnl_pct": position_risk.unrealized_pnl_pct,
                            "pnl": position_risk.unrealized_pnl
                        }
                    ))
                else:  # 5-10% loss - reduce size
                    risk_actions.append((
                        position_id,
                        "reduce_size",
                        {
                            "reason": "High unrealized loss",
                            "pnl_pct": position_risk.unrealized_pnl_pct,
                            "new_size_ratio": 0.5  # Reduce by 50%
                        }
                    ))
                    
            # Risk score check
            elif position_risk.risk_score > 80:
                risk_actions.append((
                    position_id,
                    "warning",
                    {
                        "reason": "High risk score",
                        "risk_score": position_risk.risk_score,
                        "factors": self._get_risk_factors(position_risk)
                    }
                ))
                
        return risk_actions
        
    def _calculate_position_risk(self, position_id: str, pos_data: Dict, current_price: float) -> PositionRisk:
        """Calculate comprehensive risk metrics for a position."""
        entry_price = pos_data.get("entry_price", current_price)
        size = pos_data.get("size", 0)
        leverage = pos_data.get("leverage", 1)
        entry_time = pos_data.get("entry_time", int(time.time() * 1000))
        
        # Calculate PnL
        if size > 0:  # Long position
            unrealized_pnl = (current_price - entry_price) * abs(size)
            unrealized_pnl_pct = (current_price - entry_price) / entry_price
        else:  # Short position
            unrealized_pnl = (entry_price - current_price) * abs(size)
            unrealized_pnl_pct = (entry_price - current_price) / entry_price
            
        # Calculate liquidation price (simplified)
        liquidation_price = None
        distance_to_liquidation_pct = None
        
        if leverage > 1:
            if size > 0:  # Long
                liquidation_price = entry_price * (1 - 0.9 / leverage)
                distance_to_liquidation_pct = (current_price - liquidation_price) / current_price
            else:  # Short
                liquidation_price = entry_price * (1 + 0.9 / leverage)
                distance_to_liquidation_pct = (liquidation_price - current_price) / current_price
                
        # Calculate risk score (0-100)
        risk_score = 0
        
        # PnL contribution (0-40 points)
        if unrealized_pnl_pct < -0.02:  # 2% loss
            risk_score += min(40, abs(unrealized_pnl_pct) * 400)
            
        # Time in position (0-20 points)
        time_in_position = int(time.time() * 1000) - entry_time
        if time_in_position > 24 * 60 * 60 * 1000:  # More than 24 hours
            risk_score += 20
        elif time_in_position > 4 * 60 * 60 * 1000:  # More than 4 hours
            risk_score += 10
            
        # Leverage contribution (0-20 points)
        if leverage > 5:
            risk_score += min(20, (leverage - 5) * 4)
            
        # Distance to liquidation (0-20 points)
        if distance_to_liquidation_pct is not None:
            if distance_to_liquidation_pct < 0.5:
                risk_score += 20 - (distance_to_liquidation_pct * 40)
                
        return PositionRisk(
            position_id=position_id,
            symbol=pos_data.get("symbol", "BTCUSDT"),
            size=size,
            entry_price=entry_price,
            current_price=current_price,
            unrealized_pnl=unrealized_pnl,
            unrealized_pnl_pct=unrealized_pnl_pct,
            liquidation_price=liquidation_price,
            distance_to_liquidation_pct=distance_to_liquidation_pct,
            time_in_position_ms=int(time.time() * 1000) - entry_time,
            risk_score=min(100, risk_score)
        )
        
    def _get_risk_factors(self, position_risk: PositionRisk) -> List[str]:
        """Get human-readable risk factors for a position."""
        factors = []
        
        if position_risk.unrealized_pnl_pct < -0.02:
            factors.append(f"Unrealized loss: {position_risk.unrealized_pnl_pct:.2%}")
            
        if position_risk.time_in_position_ms > 4 * 60 * 60 * 1000:
            hours = position_risk.time_in_position_ms / (60 * 60 * 1000)
            factors.append(f"Long time in position: {hours:.1f}h")
            
        if (position_risk.distance_to_liquidation_pct is not None and 
            position_risk.distance_to_liquidation_pct < 0.5):
            factors.append(f"Close to liquidation: {position_risk.distance_to_liquidation_pct:.1%}")
            
        return factors
        
    def _calculate_portfolio_risk(self) -> float:
        """Calculate overall portfolio risk score (0-1)."""
        if not self.positions:
            return 0.0
            
        # Factor in number of positions
        position_count_risk = min(1.0, len(self.positions) / self.limits.max_open_positions)
        
        # Factor in daily PnL
        daily_pnl = self._get_daily_pnl()
        daily_pnl_risk = max(0, -daily_pnl / abs(self.limits.max_daily_loss))
        
        # Combine factors
        portfolio_risk = (position_count_risk + daily_pnl_risk) / 2
        
        return min(1.0, portfolio_risk)
        
    def _get_daily_pnl(self) -> float:
        """Get today's total PnL."""
        current_time = int(time.time() * 1000)
        day_start = current_time - (24 * 60 * 60 * 1000)
        
        daily_trades = [pnl for ts, pnl in self.daily_pnl_history if ts > day_start]
        
        return sum(daily_trades)
        
    def update_market_data(self, data_type: str, data: Dict):
        """Update market data for risk calculations."""
        current_time = int(time.time() * 1000)
        
        if data_type == "open_interest":
            oi_value = data.get("openInterest", 0)
            self.oi_history.append((current_time, float(oi_value)))
            # Keep only last 5 minutes of OI data
            cutoff = current_time - (5 * 60 * 1000)
            self.oi_history = [(ts, oi) for ts, oi in self.oi_history if ts > cutoff]
            
        elif data_type == "funding_rate":
            funding_rate = data.get("fundingRate", 0) if isinstance(data, dict) else data[0].get("fundingRate", 0)
            self.funding_rate_history.append((current_time, float(funding_rate)))
            # Keep only last 24 hours
            cutoff = current_time - (24 * 60 * 60 * 1000) 
            self.funding_rate_history = [(ts, fr) for ts, fr in self.funding_rate_history if ts > cutoff]
            
        elif data_type == "liquidation":
            self.liquidation_events.append((current_time, data))
            # Keep only last 5 minutes of liquidation events
            cutoff = current_time - (5 * 60 * 1000)
            self.liquidation_events = [(ts, liq) for ts, liq in self.liquidation_events if ts > cutoff]
            
    def add_trade_pnl(self, pnl: float):
        """Add completed trade PnL to daily history."""
        current_time = int(time.time() * 1000)
        self.daily_pnl_history.append((current_time, pnl))
        
        # Keep only last 7 days
        cutoff = current_time - (7 * 24 * 60 * 60 * 1000)
        self.daily_pnl_history = [(ts, pnl) for ts, pnl in self.daily_pnl_history if ts > cutoff]
        
    def get_risk_summary(self) -> Dict:
        """Get comprehensive risk summary."""
        portfolio_risk = self._calculate_portfolio_risk()
        daily_pnl = self._get_daily_pnl()
        
        return {
            "portfolio_risk_score": portfolio_risk,
            "daily_pnl": daily_pnl,
            "positions_count": len(self.positions),
            "daily_loss_limit": self.limits.max_daily_loss,
            "max_positions": self.limits.max_open_positions,
            "recent_liquidations": len([
                liq for ts, liq in self.liquidation_events 
                if int(time.time() * 1000) - ts < 60000
            ]),
            "emergency_mode": self._emergency_mode
        }