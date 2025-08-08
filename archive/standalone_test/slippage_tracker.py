"""Standalone slippage tracker module for testing."""

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from collections import defaultdict
import statistics


@dataclass
class SlippageRecord:
    """Record of a single execution with slippage metrics."""
    timestamp: datetime
    symbol: str
    side: str  # "BUY" or "SELL"
    expected_price: float
    executed_price: float
    quantity: float
    slippage_bps: float  # Basis points (0.01%)
    execution_latency_ms: float
    market_impact_bps: float = 0.0
    
    def __post_init__(self):
        """Calculate market impact after initialization."""
        # Simple market impact estimation: slippage beyond expected spread
        if self.slippage_bps > 2.0:  # Assume 2bps normal spread
            self.market_impact_bps = self.slippage_bps - 2.0


class SlippageTracker:
    """
    Comprehensive slippage tracking and prediction system.
    
    Features:
    - Real-time slippage calculation
    - Statistical analysis and reporting
    - Execution quality scoring
    - Slippage prediction (future enhancement)
    """
    
    def __init__(self, max_records: int = 10000):
        self.slippage_records: List[SlippageRecord] = []
        self.max_records = max_records
        
        # Performance metrics
        self.total_slippage_bps = 0.0
        self.total_trades = 0
        self.total_volume = 0.0
        
        # Quality tracking
        self.quality_scores = []
        
    def record_execution(
        self,
        symbol: str,
        side: str,
        expected_price: float,
        executed_price: float,
        quantity: float,
        execution_latency_ms: float,
        timestamp: Optional[datetime] = None
    ) -> SlippageRecord:
        """
        Record a new execution and calculate slippage.
        
        Returns:
            SlippageRecord: Complete record with calculated metrics
        """
        if timestamp is None:
            timestamp = datetime.now()
            
        # Calculate slippage in basis points
        if side.upper() == "BUY":
            # For buy orders, positive slippage = paid more than expected
            slippage_bps = ((executed_price - expected_price) / expected_price) * 10000
        else:
            # For sell orders, positive slippage = received less than expected  
            slippage_bps = ((expected_price - executed_price) / expected_price) * 10000
            
        record = SlippageRecord(
            timestamp=timestamp,
            symbol=symbol,
            side=side.upper(),
            expected_price=expected_price,
            executed_price=executed_price,
            quantity=quantity,
            slippage_bps=slippage_bps,
            execution_latency_ms=execution_latency_ms
        )
        
        # Add to records
        self.slippage_records.append(record)
        
        # Update running totals
        self.total_slippage_bps += abs(slippage_bps)
        self.total_trades += 1
        self.total_volume += quantity * executed_price
        
        # Maintain max records limit
        if len(self.slippage_records) > self.max_records:
            self.slippage_records.pop(0)
            
        return record
    
    def get_slippage_statistics(self, lookback_minutes: int = 60) -> Dict[str, Any]:
        """Get comprehensive slippage statistics."""
        if not self.slippage_records:
            return {
                "total_trades": 0,
                "avg_slippage_bps": 0.0,
                "median_slippage_bps": 0.0,
                "max_slippage_bps": 0.0,
                "std_slippage_bps": 0.0
            }
            
        # Filter records by lookback period
        cutoff_time = datetime.now() - timedelta(minutes=lookback_minutes)
        recent_records = [
            record for record in self.slippage_records 
            if record.timestamp >= cutoff_time
        ]
        
        if not recent_records:
            recent_records = self.slippage_records[-100:]  # Last 100 trades
            
        slippages = [abs(record.slippage_bps) for record in recent_records]
        
        return {
            "total_trades": len(recent_records),
            "avg_slippage_bps": statistics.mean(slippages) if slippages else 0.0,
            "median_slippage_bps": statistics.median(slippages) if slippages else 0.0,
            "max_slippage_bps": max(slippages) if slippages else 0.0,
            "std_slippage_bps": statistics.stdev(slippages) if len(slippages) > 1 else 0.0,
            "total_volume": sum(r.quantity * r.executed_price for r in recent_records)
        }
    
    def get_execution_quality_score(self) -> Dict[str, Any]:
        """
        Calculate execution quality score (0-100).
        
        Factors:
        - Average slippage (lower is better)
        - Consistency (lower std deviation is better) 
        - Latency (faster is better)
        - Market impact (lower is better)
        """
        if not self.slippage_records:
            return {"score": 100, "grade": "A", "factors": {}}
        
        recent_records = self.slippage_records[-100:]  # Last 100 trades
        
        # Factor 1: Average slippage (0-40 points)
        avg_slippage = statistics.mean([abs(r.slippage_bps) for r in recent_records])
        slippage_score = max(0, 40 - avg_slippage * 2)  # 20bps = 0 points
        
        # Factor 2: Consistency (0-25 points)
        slippages = [abs(r.slippage_bps) for r in recent_records]
        consistency_score = max(0, 25 - statistics.stdev(slippages)) if len(slippages) > 1 else 25
        
        # Factor 3: Speed (0-20 points)
        avg_latency = statistics.mean([r.execution_latency_ms for r in recent_records])
        speed_score = max(0, 20 - avg_latency / 10)  # 200ms = 0 points
        
        # Factor 4: Market impact (0-15 points)
        avg_market_impact = statistics.mean([r.market_impact_bps for r in recent_records])
        impact_score = max(0, 15 - avg_market_impact)
        
        total_score = slippage_score + consistency_score + speed_score + impact_score
        
        # Assign grade
        if total_score >= 90:
            grade = "A"
        elif total_score >= 80:
            grade = "B" 
        elif total_score >= 70:
            grade = "C"
        else:
            grade = "D"
            
        return {
            "score": total_score,
            "grade": grade,
            "factors": {
                "slippage": slippage_score,
                "consistency": consistency_score,
                "speed": speed_score,
                "market_impact": impact_score
            }
        }