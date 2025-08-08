"""Virtual Trading Engine for backtesting and simulation."""
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import json

import numpy as np


@dataclass
class VirtualOrder:
    """Virtual order for simulation."""
    order_id: str
    symbol: str
    side: str  # "BUY" or "SELL"
    quantity: float
    price: float
    timestamp_ms: int
    status: str = "FILLED"
    commission: float = 0.0004  # 0.04% taker fee


@dataclass
class VirtualPosition:
    """Virtual position tracking."""
    symbol: str
    side: str  # "LONG" or "SHORT"
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    entry_time: int
    orders: List[VirtualOrder]


@dataclass
class VirtualPortfolio:
    """Virtual portfolio state."""
    initial_balance: float
    current_balance: float
    available_balance: float
    total_pnl: float
    positions: Dict[str, VirtualPosition]
    trade_history: List[Dict]
    daily_pnl: List[Tuple[int, float]]  # (timestamp, pnl)
    
    
class VirtualTradingEngine:
    """Virtual trading engine for simulation and testing."""
    
    def __init__(self, initial_balance: float = 10000.0):
        self.portfolio = VirtualPortfolio(
            initial_balance=initial_balance,
            current_balance=initial_balance,
            available_balance=initial_balance,
            total_pnl=0.0,
            positions={},
            trade_history=[],
            daily_pnl=[]
        )
        
        # Trading statistics
        self.stats = {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate": 0.0
        }
        
        self.max_portfolio_value = initial_balance
        
    def execute_market_order(self, symbol: str, side: str, quantity: float, current_price: float) -> VirtualOrder:
        """Execute a virtual market order."""
        order_id = f"virtual_{int(time.time() * 1000)}_{len(self.portfolio.trade_history)}"
        
        # Calculate commission
        notional = quantity * current_price
        commission = notional * 0.0004  # 0.04% taker fee
        
        order = VirtualOrder(
            order_id=order_id,
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=current_price,
            timestamp_ms=int(time.time() * 1000),
            commission=commission
        )
        
        # Update positions and balance
        self._process_order(order)
        
        return order
    
    def _process_order(self, order: VirtualOrder):
        """Process virtual order and update portfolio."""
        position_key = f"{order.symbol}_{'LONG' if order.side == 'BUY' else 'SHORT'}"
        current_time = int(time.time() * 1000)
        
        # Calculate order value with commission
        order_value = order.quantity * order.price
        order_cost = order_value + order.commission
        
        if order.side == "BUY":
            # Opening long position or closing short
            if position_key in self.portfolio.positions:
                position = self.portfolio.positions[position_key]
                if position.side == "LONG":
                    # Adding to long position
                    total_cost = (position.size * position.entry_price) + order_cost
                    total_size = position.size + order.quantity
                    position.entry_price = total_cost / total_size
                    position.size = total_size
                    position.orders.append(order)
                else:
                    # Closing short position
                    self._close_position(position_key, order)
            else:
                # Opening new long position
                self.portfolio.positions[position_key] = VirtualPosition(
                    symbol=order.symbol,
                    side="LONG",
                    size=order.quantity,
                    entry_price=order.price,
                    current_price=order.price,
                    unrealized_pnl=0.0,
                    entry_time=current_time,
                    orders=[order]
                )
                
            # Deduct from available balance
            self.portfolio.available_balance -= order_cost
            
        else:  # SELL
            # Opening short position or closing long
            if position_key.replace("SHORT", "LONG") in self.portfolio.positions:
                # Closing long position
                long_key = position_key.replace("SHORT", "LONG")
                self._close_position(long_key, order)
            else:
                # Opening new short position
                short_key = f"{order.symbol}_SHORT"
                self.portfolio.positions[short_key] = VirtualPosition(
                    symbol=order.symbol,
                    side="SHORT",
                    size=order.quantity,
                    entry_price=order.price,
                    current_price=order.price,
                    unrealized_pnl=0.0,
                    entry_time=current_time,
                    orders=[order]
                )
                
                # Add proceeds to available balance (minus commission)
                self.portfolio.available_balance += (order_value - order.commission)
                
    def _close_position(self, position_key: str, exit_order: VirtualOrder):
        """Close a position and calculate realized PnL."""
        if position_key not in self.portfolio.positions:
            return
            
        position = self.portfolio.positions[position_key]
        exit_price = exit_order.price
        
        # Calculate PnL
        if position.side == "LONG":
            pnl = (exit_price - position.entry_price) * position.size
        else:  # SHORT
            pnl = (position.entry_price - exit_price) * position.size
            
        # Subtract commissions
        total_commission = sum(order.commission for order in position.orders) + exit_order.commission
        realized_pnl = pnl - total_commission
        
        # Update portfolio
        self.portfolio.current_balance += realized_pnl
        self.portfolio.total_pnl += realized_pnl
        
        # Update available balance
        if position.side == "LONG":
            # Get back the proceeds from selling
            self.portfolio.available_balance += (exit_order.quantity * exit_price - exit_order.commission)
        else:
            # Return the margin for short position
            self.portfolio.available_balance += (position.size * position.entry_price)
            
        # Record trade
        trade_record = {
            "symbol": position.symbol,
            "side": position.side,
            "entry_price": position.entry_price,
            "exit_price": exit_price,
            "quantity": position.size,
            "pnl": realized_pnl,
            "entry_time": position.entry_time,
            "exit_time": int(time.time() * 1000),
            "duration_minutes": (int(time.time() * 1000) - position.entry_time) / 60000,
            "commission": total_commission
        }
        
        self.portfolio.trade_history.append(trade_record)
        
        # Update statistics
        self._update_statistics(trade_record)
        
        # Remove position
        del self.portfolio.positions[position_key]
        
        print(f"Closed {position.side} position: {realized_pnl:.4f} PnL | Duration: {trade_record['duration_minutes']:.1f}min")
        
    def update_positions(self, current_prices: Dict[str, float]):
        """Update unrealized PnL for all positions."""
        total_unrealized = 0.0
        
        for position_key, position in self.portfolio.positions.items():
            symbol = position.symbol
            if symbol in current_prices:
                current_price = current_prices[symbol]
                position.current_price = current_price
                
                if position.side == "LONG":
                    unrealized_pnl = (current_price - position.entry_price) * position.size
                else:  # SHORT
                    unrealized_pnl = (position.entry_price - current_price) * position.size
                    
                position.unrealized_pnl = unrealized_pnl
                total_unrealized += unrealized_pnl
                
        # Update portfolio value
        portfolio_value = self.portfolio.current_balance + total_unrealized
        
        # Track max portfolio value for drawdown calculation
        if portfolio_value > self.max_portfolio_value:
            self.max_portfolio_value = portfolio_value
            
        # Calculate current drawdown
        current_drawdown = (self.max_portfolio_value - portfolio_value) / self.max_portfolio_value
        if current_drawdown > self.stats["max_drawdown"]:
            self.stats["max_drawdown"] = current_drawdown
            
    def _update_statistics(self, trade_record: Dict):
        """Update trading statistics."""
        pnl = trade_record["pnl"]
        
        self.stats["total_trades"] += 1
        
        if pnl > 0:
            self.stats["winning_trades"] += 1
            current_avg_win = self.stats["avg_win"]
            win_count = self.stats["winning_trades"]
            self.stats["avg_win"] = ((current_avg_win * (win_count - 1)) + pnl) / win_count
        else:
            self.stats["losing_trades"] += 1
            current_avg_loss = self.stats["avg_loss"]
            loss_count = self.stats["losing_trades"]
            self.stats["avg_loss"] = ((current_avg_loss * (loss_count - 1)) + abs(pnl)) / loss_count
            
        # Update win rate
        self.stats["win_rate"] = self.stats["winning_trades"] / self.stats["total_trades"]
        
        # Calculate Sharpe ratio if we have enough trades
        if len(self.portfolio.trade_history) >= 10:
            returns = [trade["pnl"] / self.portfolio.initial_balance for trade in self.portfolio.trade_history]
            mean_return = np.mean(returns)
            std_return = np.std(returns)
            
            if std_return > 0:
                # Annualized Sharpe (assuming 365 * 24 * 60 minutes in a year)
                self.stats["sharpe_ratio"] = (mean_return / std_return) * np.sqrt(365 * 24 * 60)
                
    def get_portfolio_summary(self) -> Dict:
        """Get comprehensive portfolio summary."""
        total_unrealized = sum(pos.unrealized_pnl for pos in self.portfolio.positions.values())
        portfolio_value = self.portfolio.current_balance + total_unrealized
        
        return {
            "initial_balance": self.portfolio.initial_balance,
            "current_balance": self.portfolio.current_balance,
            "available_balance": self.portfolio.available_balance,
            "unrealized_pnl": total_unrealized,
            "total_pnl": self.portfolio.total_pnl,
            "portfolio_value": portfolio_value,
            "roi_percent": ((portfolio_value - self.portfolio.initial_balance) / self.portfolio.initial_balance) * 100,
            "active_positions": len(self.portfolio.positions),
            "total_trades": len(self.portfolio.trade_history),
            "statistics": self.stats.copy()
        }
        
    def get_position_details(self) -> List[Dict]:
        """Get detailed position information."""
        positions = []
        for position_key, position in self.portfolio.positions.items():
            positions.append({
                "symbol": position.symbol,
                "side": position.side,
                "size": position.size,
                "entry_price": position.entry_price,
                "current_price": position.current_price,
                "unrealized_pnl": position.unrealized_pnl,
                "entry_time": position.entry_time,
                "duration_minutes": (int(time.time() * 1000) - position.entry_time) / 60000
            })
        return positions
        
    def save_results(self, filepath: str):
        """Save trading results to JSON file."""
        results = {
            "portfolio": asdict(self.portfolio),
            "statistics": self.stats,
            "summary": self.get_portfolio_summary()
        }
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)
            
    def reset(self):
        """Reset the virtual trading engine."""
        self.portfolio = VirtualPortfolio(
            initial_balance=self.portfolio.initial_balance,
            current_balance=self.portfolio.initial_balance,
            available_balance=self.portfolio.initial_balance,
            total_pnl=0.0,
            positions={},
            trade_history=[],
            daily_pnl=[]
        )
        
        self.stats = {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate": 0.0
        }
        
        self.max_portfolio_value = self.portfolio.initial_balance