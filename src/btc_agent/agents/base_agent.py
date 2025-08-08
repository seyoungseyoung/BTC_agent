"""Base Agent class for BTC trading system."""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from datetime import datetime
import json


class BaseAgent(ABC):
    """Base class for all trading agents."""
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self.logger = self._setup_logger()
        self.is_running = False
        self.last_update = datetime.now()
        self.metrics = {}
        
    def _setup_logger(self) -> logging.Logger:
        """Setup structured logger for the agent."""
        logger = logging.getLogger(f"btc_agent.{self.name}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                f'%(asctime)s | {self.name:>12} | %(levelname)s | %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger
        
    @abstractmethod
    async def start(self) -> None:
        """Start the agent."""
        pass
        
    @abstractmethod
    async def stop(self) -> None:
        """Stop the agent."""
        pass
        
    @abstractmethod
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process data and return result."""
        pass
        
    async def run_forever(self) -> None:
        """Run the agent in daemon mode."""
        self.logger.info(f"Starting {self.name} in daemon mode")
        self.is_running = True
        
        try:
            await self.start()
            while self.is_running:
                await asyncio.sleep(0.001)  # Prevent CPU spinning
        except Exception as e:
            self.logger.error(f"Error in {self.name}: {e}")
            raise
        finally:
            await self.stop()
            
    def get_metrics(self) -> Dict[str, Any]:
        """Get agent performance metrics."""
        return {
            "name": self.name,
            "is_running": self.is_running,
            "last_update": self.last_update.isoformat(),
            "metrics": self.metrics
        }
        
    def update_metric(self, key: str, value: Any) -> None:
        """Update a specific metric."""
        self.metrics[key] = value
        self.last_update = datetime.now()
        
    def log_trade_signal(self, signal_type: str, price: float, confidence: float, metadata: Dict = None):
        """Log trading signal in structured format."""
        signal_data = {
            "timestamp": datetime.now().isoformat(),
            "agent": self.name,
            "signal_type": signal_type,
            "price": price,
            "confidence": confidence,
            "metadata": metadata or {}
        }
        self.logger.info(f"SIGNAL: {json.dumps(signal_data)}")