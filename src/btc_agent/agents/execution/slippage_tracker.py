"""Slippage tracking and analysis module."""

import time
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass


@dataclass
class SlippageRecord:
    """Individual slippage record."""
    timestamp: datetime
    symbol: str
    side: str  # "BUY" or "SELL"
    expected_price: float
    executed_price: float
    quantity: float
    slippage_bps: float  # basis points
    slippage_usd: float
    latency_ms: float
    market_impact_bps: float


class SlippageTracker:
    """Advanced slippage tracking and prediction system."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.max_records = self.config.get("max_records", 10000)
        self.slippage_records: List[SlippageRecord] = []
        
        # Rolling statistics
        self.rolling_window = self.config.get("rolling_window", 100)
        self.alert_thresholds = self.config.get("alert_thresholds", {
            "slippage_bps": 5.0,  # 5 basis points
            "latency_ms": 500.0,  # 500ms
            "market_impact_bps": 10.0  # 10 basis points
        })
        
    def record_execution(
        self,
        symbol: str,
        side: str,
        expected_price: float,
        executed_price: float,
        quantity: float,
        execution_latency_ms: float,
        market_mid_price: Optional[float] = None
    ) -> SlippageRecord:
        """Record a trade execution and calculate slippage metrics."""
        
        # Calculate slippage
        if side.upper() == "BUY":
            slippage = executed_price - expected_price
        else:  # SELL
            slippage = expected_price - executed_price
            
        slippage_bps = (slippage / expected_price) * 10000 if expected_price > 0 else 0
        slippage_usd = slippage * quantity
        
        # Calculate market impact (if mid price available)
        market_impact_bps = 0.0
        if market_mid_price:
            if side.upper() == "BUY":
                market_impact = executed_price - market_mid_price
            else:
                market_impact = market_mid_price - executed_price
            market_impact_bps = (market_impact / market_mid_price) * 10000 if market_mid_price > 0 else 0
        
        # Create record
        record = SlippageRecord(
            timestamp=datetime.now(),
            symbol=symbol,
            side=side.upper(),
            expected_price=expected_price,
            executed_price=executed_price,
            quantity=quantity,
            slippage_bps=slippage_bps,
            slippage_usd=slippage_usd,
            latency_ms=execution_latency_ms,
            market_impact_bps=market_impact_bps
        )
        
        # Store record
        self.slippage_records.append(record)
        
        # Maintain rolling window
        if len(self.slippage_records) > self.max_records:
            self.slippage_records = self.slippage_records[-self.max_records:]
            
        return record
        
    def get_slippage_statistics(self, lookback_minutes: int = 60) -> Dict[str, Any]:
        """Get comprehensive slippage statistics."""
        cutoff_time = datetime.now() - timedelta(minutes=lookback_minutes)
        recent_records = [r for r in self.slippage_records if r.timestamp >= cutoff_time]
        
        if not recent_records:
            return {"error": "No recent records available"}
            
        # Calculate statistics
        slippages = [r.slippage_bps for r in recent_records]
        latencies = [r.latency_ms for r in recent_records]
        market_impacts = [r.market_impact_bps for r in recent_records]
        
        buy_records = [r for r in recent_records if r.side == "BUY"]
        sell_records = [r for r in recent_records if r.side == "SELL"]
        
        stats = {
            "lookback_minutes": lookback_minutes,
            "total_trades": len(recent_records),
            "buy_trades": len(buy_records),
            "sell_trades": len(sell_records),
            
            # Slippage statistics
            "slippage": {
                "mean_bps": np.mean(slippages),
                "median_bps": np.median(slippages),
                "std_bps": np.std(slippages),
                "min_bps": np.min(slippages),
                "max_bps": np.max(slippages),
                "p95_bps": np.percentile(slippages, 95),
                "p99_bps": np.percentile(slippages, 99)
            },
            
            # Latency statistics
            "latency": {
                "mean_ms": np.mean(latencies),
                "median_ms": np.median(latencies),
                "p95_ms": np.percentile(latencies, 95),
                "p99_ms": np.percentile(latencies, 99),
                "max_ms": np.max(latencies)
            },
            
            # Market impact statistics
            "market_impact": {
                "mean_bps": np.mean(market_impacts) if market_impacts else 0,
                "median_bps": np.median(market_impacts) if market_impacts else 0,
                "p95_bps": np.percentile(market_impacts, 95) if market_impacts else 0
            },
            
            # Directional analysis
            "by_side": {
                "buy": {
                    "mean_slippage_bps": np.mean([r.slippage_bps for r in buy_records]) if buy_records else 0,
                    "mean_latency_ms": np.mean([r.latency_ms for r in buy_records]) if buy_records else 0
                },
                "sell": {
                    "mean_slippage_bps": np.mean([r.slippage_bps for r in sell_records]) if sell_records else 0,
                    "mean_latency_ms": np.mean([r.latency_ms for r in sell_records]) if sell_records else 0
                }
            }
        }
        
        return stats
        
    def predict_slippage(
        self, 
        side: str, 
        quantity: float, 
        current_spread_bps: float,
        market_volatility: float = 0.0
    ) -> Dict[str, float]:
        """Predict expected slippage based on historical data."""
        
        # Get recent records for the same side
        recent_records = self.slippage_records[-self.rolling_window:] if len(self.slippage_records) >= self.rolling_window else self.slippage_records
        side_records = [r for r in recent_records if r.side == side.upper()]
        
        if not side_records:
            # Fallback prediction based on spread
            return {
                "predicted_slippage_bps": current_spread_bps / 2,  # Half spread assumption
                "confidence": 0.3,
                "sample_size": 0
            }
            
        # Historical slippage analysis
        historical_slippages = [r.slippage_bps for r in side_records]
        base_slippage = np.mean(historical_slippages)
        
        # Adjust for quantity (larger orders typically have more slippage)
        avg_quantity = np.mean([r.quantity for r in side_records])
        quantity_adjustment = 1.0 + (quantity / avg_quantity - 1.0) * 0.2  # 20% adjustment factor
        
        # Adjust for volatility
        volatility_adjustment = 1.0 + market_volatility * 0.5  # 50% adjustment factor
        
        # Adjust for current spread
        avg_impact = np.mean([r.market_impact_bps for r in side_records if r.market_impact_bps != 0])
        spread_adjustment = max(0.5, current_spread_bps / 2) if avg_impact == 0 else 1.0
        
        predicted_slippage = base_slippage * quantity_adjustment * volatility_adjustment * spread_adjustment
        
        # Confidence based on sample size and consistency
        sample_size = len(side_records)
        consistency = 1.0 - (np.std(historical_slippages) / abs(base_slippage)) if base_slippage != 0 else 0.5
        confidence = min(0.95, (sample_size / 50) * consistency)
        
        return {
            "predicted_slippage_bps": predicted_slippage,
            "confidence": confidence,
            "sample_size": sample_size,
            "base_slippage_bps": base_slippage,
            "quantity_adjustment": quantity_adjustment,
            "volatility_adjustment": volatility_adjustment
        }
        
    def check_slippage_alerts(self, lookback_minutes: int = 5) -> List[Dict[str, Any]]:
        """Check for slippage alerts based on recent performance."""
        alerts = []
        
        cutoff_time = datetime.now() - timedelta(minutes=lookback_minutes)
        recent_records = [r for r in self.slippage_records if r.timestamp >= cutoff_time]
        
        if not recent_records:
            return alerts
            
        # Check average slippage
        avg_slippage = np.mean([r.slippage_bps for r in recent_records])
        if abs(avg_slippage) > self.alert_thresholds["slippage_bps"]:
            alerts.append({
                "type": "HIGH_SLIPPAGE",
                "severity": "WARNING" if abs(avg_slippage) < self.alert_thresholds["slippage_bps"] * 2 else "CRITICAL",
                "message": f"Average slippage {avg_slippage:.2f}bps exceeds threshold {self.alert_thresholds['slippage_bps']}bps",
                "value": avg_slippage,
                "threshold": self.alert_thresholds["slippage_bps"],
                "sample_size": len(recent_records)
            })
            
        # Check latency
        avg_latency = np.mean([r.latency_ms for r in recent_records])
        if avg_latency > self.alert_thresholds["latency_ms"]:
            alerts.append({
                "type": "HIGH_LATENCY",
                "severity": "WARNING" if avg_latency < self.alert_thresholds["latency_ms"] * 2 else "CRITICAL",
                "message": f"Average latency {avg_latency:.1f}ms exceeds threshold {self.alert_thresholds['latency_ms']}ms",
                "value": avg_latency,
                "threshold": self.alert_thresholds["latency_ms"],
                "sample_size": len(recent_records)
            })
            
        # Check market impact
        market_impacts = [r.market_impact_bps for r in recent_records if r.market_impact_bps != 0]
        if market_impacts:
            avg_market_impact = np.mean(market_impacts)
            if abs(avg_market_impact) > self.alert_thresholds["market_impact_bps"]:
                alerts.append({
                    "type": "HIGH_MARKET_IMPACT",
                    "severity": "WARNING",
                    "message": f"Average market impact {avg_market_impact:.2f}bps exceeds threshold {self.alert_thresholds['market_impact_bps']}bps",
                    "value": avg_market_impact,
                    "threshold": self.alert_thresholds["market_impact_bps"],
                    "sample_size": len(market_impacts)
                })
                
        return alerts
        
    def get_execution_quality_score(self, lookback_minutes: int = 30) -> Dict[str, Any]:
        """Calculate overall execution quality score."""
        cutoff_time = datetime.now() - timedelta(minutes=lookback_minutes)
        recent_records = [r for r in self.slippage_records if r.timestamp >= cutoff_time]
        
        if not recent_records:
            return {"score": 0.0, "components": {}, "sample_size": 0}
            
        # Component scores (0-100)
        slippages = [abs(r.slippage_bps) for r in recent_records]
        latencies = [r.latency_ms for r in recent_records]
        
        # Slippage score (lower is better)
        avg_slippage = np.mean(slippages)
        slippage_score = max(0, 100 - (avg_slippage / self.alert_thresholds["slippage_bps"]) * 50)
        
        # Latency score (lower is better)
        avg_latency = np.mean(latencies)
        latency_score = max(0, 100 - (avg_latency / self.alert_thresholds["latency_ms"]) * 50)
        
        # Consistency score
        slippage_consistency = max(0, 100 - (np.std(slippages) / max(1, avg_slippage)) * 30)
        
        # Overall score (weighted average)
        overall_score = (slippage_score * 0.5 + latency_score * 0.3 + slippage_consistency * 0.2)
        
        return {
            "score": overall_score,
            "grade": "A" if overall_score >= 90 else "B" if overall_score >= 75 else "C" if overall_score >= 60 else "D",
            "components": {
                "slippage_score": slippage_score,
                "latency_score": latency_score,
                "consistency_score": slippage_consistency
            },
            "sample_size": len(recent_records),
            "avg_slippage_bps": avg_slippage,
            "avg_latency_ms": avg_latency
        }
        
    def export_records_csv(self, lookback_hours: int = 24) -> str:
        """Export recent slippage records as CSV string."""
        cutoff_time = datetime.now() - timedelta(hours=lookback_hours)
        recent_records = [r for r in self.slippage_records if r.timestamp >= cutoff_time]
        
        if not recent_records:
            return "No records found for the specified time range"
            
        # CSV header
        csv_lines = [
            "timestamp,symbol,side,expected_price,executed_price,quantity,slippage_bps,slippage_usd,latency_ms,market_impact_bps"
        ]
        
        # Data rows
        for record in recent_records:
            csv_lines.append(
                f"{record.timestamp.isoformat()},{record.symbol},{record.side},"
                f"{record.expected_price},{record.executed_price},{record.quantity},"
                f"{record.slippage_bps:.4f},{record.slippage_usd:.4f},"
                f"{record.latency_ms:.2f},{record.market_impact_bps:.4f}"
            )
            
        return "\n".join(csv_lines)