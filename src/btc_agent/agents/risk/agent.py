"""RiskAgent - Advanced risk management and position control."""

import asyncio
import json
import time
import numpy as np
import redis.asyncio as redis
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
from enum import Enum

from ..base_agent import BaseAgent


class RiskLevel(Enum):
    """Risk level enumeration."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


class RiskAgent(BaseAgent):
    """Comprehensive risk management agent with multiple protection layers."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Risk", config)
        self.redis_client = None
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        
        # Risk parameters
        self.max_position_size = self.config.get("max_position_size", 0.1)  # 10% of portfolio
        self.max_daily_loss = self.config.get("max_daily_loss", 0.05)  # 5% daily loss limit
        self.max_drawdown = self.config.get("max_drawdown", 0.15)  # 15% max drawdown
        self.max_leverage = self.config.get("max_leverage", 3.0)
        self.max_correlation = self.config.get("max_correlation", 0.7)
        
        # Dynamic risk adjustments
        self.volatility_adjustment = self.config.get("volatility_adjustment", True)
        self.funding_rate_threshold = self.config.get("funding_rate_threshold", 0.001)  # 0.1%
        self.liquidation_distance_min = self.config.get("liquidation_distance_min", 0.05)  # 5%
        
        # Circuit breakers
        self.high_latency_threshold_ms = self.config.get("high_latency_threshold", 300)
        self.consecutive_losses_limit = self.config.get("consecutive_losses_limit", 5)
        self.rapid_drawdown_threshold = self.config.get("rapid_drawdown_threshold", 0.03)  # 3% in 10min
        
        # Portfolio state
        self.portfolio = {
            "balance": 10000.0,
            "positions": {},
            "daily_pnl": 0.0,
            "peak_balance": 10000.0,
            "current_drawdown": 0.0,
            "leverage": 0.0
        }
        
        # Risk metrics
        self.risk_metrics = {
            "current_risk_level": RiskLevel.LOW,
            "var_95": 0.0,  # Value at Risk 95%
            "cvar_95": 0.0,  # Conditional VaR
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "consecutive_losses": 0,
            "alerts_triggered": 0
        }
        
        # Historical data
        self.pnl_history = []
        self.risk_events = []
        self.circuit_breaker_active = False
        
    async def start(self) -> None:
        """Initialize risk monitoring systems."""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("RiskAgent connected to Redis")
            
            # Start monitoring loops
            asyncio.create_task(self._monitor_positions())
            asyncio.create_task(self._monitor_market_conditions())
            asyncio.create_task(self._risk_calculation_loop())
            asyncio.create_task(self._circuit_breaker_loop())
            
        except Exception as e:
            self.logger.error(f"Failed to start RiskAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("RiskAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process risk-related events and signals."""
        try:
            event_type = data.get("event_type", "unknown")
            
            if event_type == "pre_trade_check":
                return await self._pre_trade_risk_check(data)
            elif event_type == "position_update":
                await self._update_position(data)
            elif event_type == "pnl_update":
                await self._update_pnl(data)
            elif event_type == "market_alert":
                await self._handle_market_alert(data)
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing risk event: {e}")
            return None
            
    async def _pre_trade_risk_check(self, signal: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comprehensive pre-trade risk checks."""
        try:
            checks_passed = True
            risk_warnings = []
            risk_score = 0.0
            
            # Check circuit breaker
            if self.circuit_breaker_active:
                checks_passed = False
                risk_warnings.append("Circuit breaker active - trading halted")
                return {
                    "approved": False,
                    "reason": "Circuit breaker active",
                    "risk_score": 1.0
                }
                
            # Check position size limits
            position_size = signal.get("position_size", 0)
            if position_size > self.max_position_size:
                checks_passed = False
                risk_warnings.append(f"Position size {position_size:.2%} exceeds limit {self.max_position_size:.2%}")
                risk_score += 0.3
                
            # Check daily loss limit
            if abs(self.portfolio["daily_pnl"]) > self.portfolio["balance"] * self.max_daily_loss:
                checks_passed = False
                risk_warnings.append(f"Daily loss limit reached: {self.portfolio['daily_pnl']:.2f}")
                risk_score += 0.4
                
            # Check leverage
            new_leverage = await self._calculate_new_leverage(signal)
            if new_leverage > self.max_leverage:
                checks_passed = False
                risk_warnings.append(f"Leverage {new_leverage:.2f}x exceeds limit {self.max_leverage}x")
                risk_score += 0.3
                
            # Check drawdown
            if self.portfolio["current_drawdown"] > self.max_drawdown * 0.8:  # 80% of max drawdown
                checks_passed = False
                risk_warnings.append(f"Approaching max drawdown: {self.portfolio['current_drawdown']:.2%}")
                risk_score += 0.5
                
            # Check consecutive losses
            if self.risk_metrics["consecutive_losses"] >= self.consecutive_losses_limit - 1:
                position_size *= 0.5  # Reduce position size
                risk_warnings.append(f"Consecutive losses: reducing position to {position_size:.2%}")
                risk_score += 0.2
                
            # Volatility adjustment
            if self.volatility_adjustment:
                current_volatility = await self._get_current_volatility()
                if current_volatility > 0.03:  # 3% volatility
                    volatility_multiplier = 1.0 / (1 + current_volatility * 10)
                    position_size *= volatility_multiplier
                    risk_warnings.append(f"High volatility: position adjusted to {position_size:.2%}")
                    risk_score += 0.1
                    
            # Calculate final risk score
            risk_score = min(1.0, risk_score)
            
            # Update risk level
            if risk_score < 0.2:
                self.risk_metrics["current_risk_level"] = RiskLevel.LOW
            elif risk_score < 0.4:
                self.risk_metrics["current_risk_level"] = RiskLevel.MEDIUM
            elif risk_score < 0.6:
                self.risk_metrics["current_risk_level"] = RiskLevel.HIGH
            elif risk_score < 0.8:
                self.risk_metrics["current_risk_level"] = RiskLevel.CRITICAL
            else:
                self.risk_metrics["current_risk_level"] = RiskLevel.EMERGENCY
                
            # Log risk event
            if risk_warnings:
                self.logger.warning(f"Risk warnings: {'; '.join(risk_warnings)}")
                self.risk_events.append({
                    "timestamp": datetime.now(),
                    "type": "pre_trade_check",
                    "warnings": risk_warnings,
                    "risk_score": risk_score,
                    "approved": checks_passed
                })
                
            return {
                "approved": checks_passed,
                "adjusted_position_size": position_size,
                "risk_score": risk_score,
                "risk_level": self.risk_metrics["current_risk_level"].value,
                "warnings": risk_warnings
            }
            
        except Exception as e:
            self.logger.error(f"Error in pre-trade risk check: {e}")
            return {
                "approved": False,
                "reason": f"Risk check error: {e}",
                "risk_score": 1.0
            }
            
    async def _monitor_positions(self) -> None:
        """Monitor open positions for risk events."""
        while self.is_running:
            try:
                # Check each position
                for position_id, position in self.portfolio["positions"].items():
                    # Check stop loss
                    if "stop_loss" in position:
                        current_price = await self._get_current_price(position["symbol"])
                        if position["side"] == "long" and current_price <= position["stop_loss"]:
                            await self._trigger_stop_loss(position_id)
                        elif position["side"] == "short" and current_price >= position["stop_loss"]:
                            await self._trigger_stop_loss(position_id)
                            
                    # Check liquidation distance
                    liquidation_distance = await self._calculate_liquidation_distance(position)
                    if liquidation_distance < self.liquidation_distance_min:
                        await self._reduce_position(position_id, 0.5)  # Reduce by 50%
                        self.logger.warning(
                            f"Position {position_id} too close to liquidation: {liquidation_distance:.2%}"
                        )
                        
                await asyncio.sleep(1)  # Check every second
                
            except Exception as e:
                self.logger.error(f"Error monitoring positions: {e}")
                await asyncio.sleep(5)
                
    async def _monitor_market_conditions(self) -> None:
        """Monitor market conditions for risk events."""
        while self.is_running:
            try:
                # Check funding rate
                funding_rate = await self._get_funding_rate()
                if abs(funding_rate) > self.funding_rate_threshold:
                    self.logger.warning(f"High funding rate detected: {funding_rate:.4%}")
                    await self._adjust_for_funding_rate(funding_rate)
                    
                # Check market volatility
                volatility = await self._get_current_volatility()
                if volatility > 0.05:  # 5% volatility
                    self.logger.warning(f"Extreme volatility detected: {volatility:.2%}")
                    await self._reduce_all_positions(0.5)  # Reduce all positions by 50%
                    
                # Check correlation risk
                correlation = await self._calculate_portfolio_correlation()
                if correlation > self.max_correlation:
                    self.logger.warning(f"High portfolio correlation: {correlation:.2f}")
                    
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Error monitoring market conditions: {e}")
                await asyncio.sleep(60)
                
    async def _risk_calculation_loop(self) -> None:
        """Calculate and update risk metrics periodically."""
        while self.is_running:
            try:
                await asyncio.sleep(300)  # Calculate every 5 minutes
                
                # Calculate VaR and CVaR
                if len(self.pnl_history) >= 100:
                    returns = np.array([p["pnl_pct"] for p in self.pnl_history[-100:]])
                    self.risk_metrics["var_95"] = np.percentile(returns, 5)
                    self.risk_metrics["cvar_95"] = np.mean(returns[returns <= self.risk_metrics["var_95"]])
                    
                # Calculate Sharpe ratio
                if len(self.pnl_history) >= 30:
                    returns = np.array([p["pnl_pct"] for p in self.pnl_history[-30:]])
                    if np.std(returns) > 0:
                        self.risk_metrics["sharpe_ratio"] = (
                            np.mean(returns) / np.std(returns) * np.sqrt(365 * 24 * 60)
                        )
                        
                # Calculate Sortino ratio
                if len(self.pnl_history) >= 30:
                    returns = np.array([p["pnl_pct"] for p in self.pnl_history[-30:]])
                    downside_returns = returns[returns < 0]
                    if len(downside_returns) > 0 and np.std(downside_returns) > 0:
                        self.risk_metrics["sortino_ratio"] = (
                            np.mean(returns) / np.std(downside_returns) * np.sqrt(365 * 24 * 60)
                        )
                        
                # Publish risk metrics
                await self._publish_risk_metrics()
                
            except Exception as e:
                self.logger.error(f"Error calculating risk metrics: {e}")
                
    async def _circuit_breaker_loop(self) -> None:
        """Monitor for circuit breaker triggers."""
        while self.is_running:
            try:
                # Check rapid drawdown
                recent_pnl = sum(p["pnl_usd"] for p in self.pnl_history[-10:]) if len(self.pnl_history) >= 10 else 0
                rapid_drawdown = abs(recent_pnl) / self.portfolio["balance"]
                
                if rapid_drawdown > self.rapid_drawdown_threshold:
                    self.circuit_breaker_active = True
                    self.logger.critical(f"CIRCUIT BREAKER TRIGGERED: Rapid drawdown {rapid_drawdown:.2%}")
                    await self._emergency_liquidation()
                    
                    # Cool down period
                    await asyncio.sleep(600)  # 10 minutes
                    self.circuit_breaker_active = False
                    self.logger.info("Circuit breaker deactivated")
                    
                # Check high latency
                latency = await self._get_system_latency()
                if latency > self.high_latency_threshold_ms:
                    self.logger.warning(f"High system latency detected: {latency:.1f}ms")
                    await self._pause_new_trades(60)  # Pause for 1 minute
                    
                await asyncio.sleep(10)  # Check every 10 seconds
                
            except Exception as e:
                self.logger.error(f"Error in circuit breaker loop: {e}")
                await asyncio.sleep(30)
                
    async def _update_position(self, data: Dict[str, Any]) -> None:
        """Update position information."""
        position_id = data.get("position_id")
        position_data = data.get("position")
        
        if position_id and position_data:
            self.portfolio["positions"][position_id] = position_data
            
            # Recalculate portfolio metrics
            total_exposure = sum(
                p.get("notional_value", 0) for p in self.portfolio["positions"].values()
            )
            self.portfolio["leverage"] = total_exposure / self.portfolio["balance"]
            
    async def _update_pnl(self, data: Dict[str, Any]) -> None:
        """Update PnL information."""
        pnl_usd = data.get("pnl_usd", 0)
        pnl_pct = data.get("pnl_pct", 0)
        
        # Update portfolio
        self.portfolio["balance"] += pnl_usd
        self.portfolio["daily_pnl"] += pnl_usd
        
        # Update drawdown
        if self.portfolio["balance"] > self.portfolio["peak_balance"]:
            self.portfolio["peak_balance"] = self.portfolio["balance"]
            self.portfolio["current_drawdown"] = 0
        else:
            self.portfolio["current_drawdown"] = (
                (self.portfolio["peak_balance"] - self.portfolio["balance"]) / 
                self.portfolio["peak_balance"]
            )
            
        # Update consecutive losses
        if pnl_usd < 0:
            self.risk_metrics["consecutive_losses"] += 1
        else:
            self.risk_metrics["consecutive_losses"] = 0
            
        # Store in history
        self.pnl_history.append({
            "timestamp": datetime.now(),
            "pnl_usd": pnl_usd,
            "pnl_pct": pnl_pct,
            "balance": self.portfolio["balance"],
            "drawdown": self.portfolio["current_drawdown"]
        })
        
        # Maintain rolling window
        if len(self.pnl_history) > 10000:
            self.pnl_history = self.pnl_history[-10000:]
            
    async def _calculate_new_leverage(self, signal: Dict[str, Any]) -> float:
        """Calculate new leverage if signal is executed."""
        position_size = signal.get("position_size", 0)
        entry_price = signal.get("entry_price", 0)
        
        new_notional = position_size * self.portfolio["balance"]
        total_exposure = sum(
            p.get("notional_value", 0) for p in self.portfolio["positions"].values()
        ) + new_notional
        
        return total_exposure / self.portfolio["balance"]
        
    async def _calculate_liquidation_distance(self, position: Dict[str, Any]) -> float:
        """Calculate distance to liquidation price."""
        # Simplified calculation - would be more complex in practice
        leverage = position.get("leverage", 1.0)
        maintenance_margin = 0.005  # 0.5%
        
        if position["side"] == "long":
            liquidation_price = position["entry_price"] * (1 - 1/leverage + maintenance_margin)
            current_price = await self._get_current_price(position["symbol"])
            distance = (current_price - liquidation_price) / current_price
        else:
            liquidation_price = position["entry_price"] * (1 + 1/leverage - maintenance_margin)
            current_price = await self._get_current_price(position["symbol"])
            distance = (liquidation_price - current_price) / current_price
            
        return max(0, distance)
        
    async def _calculate_portfolio_correlation(self) -> float:
        """Calculate portfolio correlation (placeholder)."""
        # Would calculate correlation between positions
        return 0.3
        
    async def _get_current_price(self, symbol: str) -> float:
        """Get current price for a symbol."""
        # Would fetch from market data
        return 114500.0
        
    async def _get_current_volatility(self) -> float:
        """Get current market volatility."""
        # Would calculate from recent price data
        return 0.015  # 1.5%
        
    async def _get_funding_rate(self) -> float:
        """Get current funding rate."""
        # Would fetch from exchange
        return 0.0001  # 0.01%
        
    async def _get_system_latency(self) -> float:
        """Get current system latency."""
        # Would measure actual system latency
        return 50.0  # 50ms
        
    async def _trigger_stop_loss(self, position_id: str) -> None:
        """Trigger stop loss for a position."""
        self.logger.warning(f"Stop loss triggered for position {position_id}")
        # Would send order to close position
        
    async def _reduce_position(self, position_id: str, reduction_factor: float) -> None:
        """Reduce a position by a factor."""
        self.logger.info(f"Reducing position {position_id} by {reduction_factor:.0%}")
        # Would send order to reduce position
        
    async def _reduce_all_positions(self, reduction_factor: float) -> None:
        """Reduce all positions by a factor."""
        self.logger.warning(f"Reducing all positions by {reduction_factor:.0%}")
        for position_id in self.portfolio["positions"]:
            await self._reduce_position(position_id, reduction_factor)
            
    async def _adjust_for_funding_rate(self, funding_rate: float) -> None:
        """Adjust positions based on funding rate."""
        # Would adjust position sizes based on funding costs
        pass
        
    async def _emergency_liquidation(self) -> None:
        """Emergency liquidation of all positions."""
        self.logger.critical("EMERGENCY LIQUIDATION INITIATED")
        # Would close all positions immediately
        
    async def _pause_new_trades(self, seconds: int) -> None:
        """Pause new trades for specified duration."""
        self.logger.warning(f"Pausing new trades for {seconds} seconds")
        # Would set a flag to block new trades
        
    async def _publish_risk_metrics(self) -> None:
        """Publish risk metrics to Redis."""
        try:
            metrics = {
                "timestamp": int(time.time() * 1000),
                "agent": self.name,
                "portfolio": self.portfolio,
                "risk_metrics": {
                    "risk_level": self.risk_metrics["current_risk_level"].value,
                    "var_95": self.risk_metrics["var_95"],
                    "cvar_95": self.risk_metrics["cvar_95"],
                    "sharpe_ratio": self.risk_metrics["sharpe_ratio"],
                    "sortino_ratio": self.risk_metrics["sortino_ratio"],
                    "consecutive_losses": self.risk_metrics["consecutive_losses"]
                },
                "circuit_breaker_active": self.circuit_breaker_active
            }
            
            stream_data = {
                "metrics": json.dumps(metrics),
                "timestamp": str(metrics["timestamp"]),
                "agent": self.name
            }
            
            await self.redis_client.xadd("risk:metrics", stream_data, maxlen=1000)
            
        except Exception as e:
            self.logger.error(f"Error publishing risk metrics: {e}")
            
    async def _handle_market_alert(self, alert: Dict[str, Any]) -> None:
        """Handle market alert from other agents."""
        alert_type = alert.get("type")
        severity = alert.get("severity")
        
        if severity == "CRITICAL":
            self.logger.critical(f"Market alert: {alert_type}")
            await self._reduce_all_positions(0.5)
        elif severity == "WARNING":
            self.logger.warning(f"Market alert: {alert_type}")
            
        self.risk_metrics["alerts_triggered"] += 1
        
    async def get_risk_status(self) -> Dict[str, Any]:
        """Get comprehensive risk status."""
        return {
            "agent": self.name,
            "status": "healthy" if self.is_running else "stopped",
            "risk_level": self.risk_metrics["current_risk_level"].value,
            "circuit_breaker": self.circuit_breaker_active,
            "portfolio": {
                "balance": self.portfolio["balance"],
                "daily_pnl": self.portfolio["daily_pnl"],
                "current_drawdown": self.portfolio["current_drawdown"],
                "leverage": self.portfolio["leverage"],
                "positions_count": len(self.portfolio["positions"])
            },
            "risk_metrics": self.risk_metrics,
            "recent_risk_events": len(self.risk_events),
            "alerts_triggered": self.risk_metrics["alerts_triggered"]
        }