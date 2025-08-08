"""Adaptive backtesting engine with immediate post-trade parameter updates."""
import asyncio
import time
import json
import requests
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import numpy as np
import numba as nb
import random


@nb.jit(nopython=True, cache=True)
def fast_ema(prices: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1)
    ema = np.empty_like(prices)
    ema[0] = prices[0]
    for i in range(1, len(prices)):
        ema[i] = alpha * prices[i] + (1 - alpha) * ema[i-1]
    return ema


@nb.jit(nopython=True, cache=True)
def fast_rsi(prices: np.ndarray, period: int) -> np.ndarray:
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
def calculate_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> float:
    if len(highs) < period + 1:
        return 0.01
    
    true_ranges = np.empty(len(highs) - 1)
    for i in range(1, len(highs)):
        high_low = highs[i] - lows[i]
        high_close = abs(highs[i] - closes[i-1])
        low_close = abs(lows[i] - closes[i-1])
        true_ranges[i-1] = max(high_low, high_close, low_close)
    
    return np.mean(true_ranges[-period:])


@dataclass
class AdaptiveParameterSet:
    ema_fast: int = 20
    ema_slow: int = 50
    rsi_period: int = 14
    rsi_overbought: int = 70
    rsi_oversold: int = 30
    min_trend_strength: float = 0.002
    volume_threshold: float = 1.1
    base_risk_pct: float = 1.0  # Always 100% - kept for compatibility
    stop_loss_atr_mult: float = 1.5
    take_profit_atr_mult: float = 3.0
    max_hold_hours: int = 24
    
    # Performance tracking
    win_rate: float = 0.0
    avg_profit: float = 0.0
    trades_count: int = 0
    recent_pnl: float = 0.0
    adaptation_score: float = 0.0


class TradeBasedParameterTuner:
    """Updates parameters immediately after each trade based on outcome."""
    
    def __init__(self):
        self.parameter_ranges = {
            'ema_fast': (5, 40),
            'ema_slow': (20, 100),
            'rsi_period': (8, 25),
            'rsi_overbought': (60, 90),
            'rsi_oversold': (10, 40),
            'min_trend_strength': (0.0005, 0.01),
            'volume_threshold': (0.8, 2.0),
            'base_risk_pct': (0.005, 0.05),
            'stop_loss_atr_mult': (1.5, 4.0),
            'take_profit_atr_mult': (1.5, 5.0),
            'max_hold_hours': (6, 48)
        }
        
    def adapt_parameters_after_trade(self, current_params: AdaptiveParameterSet, 
                                   trade_result: Dict, market_indicators: Dict) -> AdaptiveParameterSet:
        """Immediately adapt parameters based on trade outcome and current market."""
        new_params = AdaptiveParameterSet(**asdict(current_params))
        
        trade_pnl = trade_result['pnl_pct']
        close_reason = trade_result['close_reason']
        hold_hours = trade_result['hold_hours']
        
        # Update performance tracking
        new_params.trades_count = current_params.trades_count + 1
        new_params.recent_pnl = trade_pnl
        
        # Adaptation based on trade outcome
        if trade_pnl > 0:  # Winning trade - reinforce current parameters
            new_params.adaptation_score = min(current_params.adaptation_score + 0.1, 1.0)
            # Slight bias toward current settings
            adaptation_factor = 0.1
        else:  # Losing trade - modify parameters more aggressively
            new_params.adaptation_score = max(current_params.adaptation_score - 0.15, -1.0)
            adaptation_factor = 0.25
        
        # Specific adaptations based on close reason
        if close_reason == 'stop_loss':
            if trade_pnl < -0.01:  # Significant loss
                # Widen stops more aggressively  
                new_params.stop_loss_atr_mult = min(current_params.stop_loss_atr_mult * 1.3, 4.0)
                # Make entry more conservative
                new_params.min_trend_strength = min(current_params.min_trend_strength * 1.5, 0.01)
                # Make EMA more responsive to avoid late entries
                new_params.ema_fast = max(int(current_params.ema_fast * 0.8), 5)
                new_params.ema_slow = max(int(current_params.ema_slow * 0.9), 20)
            
        elif close_reason == 'take_profit':
            # Winning trade - can be more aggressive
            # Slightly tighter take profits to lock in gains faster
            new_params.take_profit_atr_mult = max(current_params.take_profit_atr_mult * 0.9, 1.5)
            # Make entry slightly more aggressive
            new_params.min_trend_strength = max(current_params.min_trend_strength * 0.8, 0.0005)
            
        elif close_reason == 'timeout':
            # Held too long - adjust holding time and trend parameters
            if trade_pnl < 0:
                new_params.max_hold_hours = max(int(current_params.max_hold_hours * 0.7), 6)
                # Make trend detection more responsive
                new_params.ema_fast = max(int(current_params.ema_fast * 0.7), 5)
                new_params.ema_slow = max(int(current_params.ema_slow * 0.8), 20)
        
        # Market condition adaptations
        current_rsi = market_indicators['rsi']
        trend_strength = market_indicators['trend_strength']
        volume_ratio = market_indicators['volume_ratio']
        
        # RSI-based adaptations
        if current_rsi > 80:  # Extreme overbought
            new_params.rsi_overbought = min(current_params.rsi_overbought - 5, 90)
        elif current_rsi < 20:  # Extreme oversold
            new_params.rsi_oversold = max(current_params.rsi_oversold + 5, 10)
            
        # Volatility-based adaptations
        atr_pct = market_indicators['atr_pct']
        if atr_pct > 0.025:  # High volatility
            # More conservative in volatile markets
            new_params.min_trend_strength = min(current_params.min_trend_strength * 1.3, 0.01)
            new_params.volume_threshold = min(current_params.volume_threshold * 1.2, 2.0)
            # Widen stops in volatile markets
            new_params.stop_loss_atr_mult = min(current_params.stop_loss_atr_mult * 1.1, 4.0)
        elif atr_pct < 0.01:  # Low volatility
            # More aggressive in calm markets
            new_params.min_trend_strength = max(current_params.min_trend_strength * 0.8, 0.0005)
            # Tighter stops in calm markets
            new_params.stop_loss_atr_mult = max(current_params.stop_loss_atr_mult * 0.95, 1.5)
            
        # Random exploration (Thompson Sampling approach)
        if random.random() < 0.1:  # 10% chance of exploration
            param_to_explore = random.choice(list(self.parameter_ranges.keys()))
            min_val, max_val = self.parameter_ranges[param_to_explore]
            
            if param_to_explore in ['ema_fast', 'ema_slow', 'rsi_period', 'rsi_overbought', 'rsi_oversold', 'max_hold_hours']:
                new_val = random.randint(int(min_val), int(max_val))
            else:
                new_val = random.uniform(min_val, max_val)
            
            setattr(new_params, param_to_explore, new_val)
        
        return new_params


class AdaptiveBacktester:
    """Adaptive backtesting engine with immediate post-trade parameter updates."""
    
    def __init__(self):
        self.initial_balance = 10000.0
        self.balance = 10000.0
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0
        
        # Fee structure
        self.maker_fee = 0.0002
        self.taker_fee = 0.0004
        
        # Adaptive parameter system
        self.current_params = AdaptiveParameterSet()
        self.parameter_tuner = TradeBasedParameterTuner()
        
        # Tracking
        self.market_data = []
        self.trades = []
        self.parameter_evolution = []
        self.adaptation_events = []
        
    async def fetch_15min_data(self, hours: int = 168) -> List[Dict]:
        """Fetch 15-minute candle data."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "15m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1000
        }
        
        print(f"Fetching {hours}h of 15-minute data for adaptive backtesting...")
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        klines = response.json()
        
        data = []
        for kline in klines:
            data.append({
                "timestamp": int(kline[0]),
                "open": float(kline[1]),
                "high": float(kline[2]),
                "low": float(kline[3]),
                "close": float(kline[4]),
                "volume": float(kline[5])
            })
        
        print(f"SUCCESS: Fetched {len(data)} 15-minute bars")
        return data
    
    def calculate_indicators(self, current_index: int) -> Optional[Dict]:
        """Calculate technical indicators with current adaptive parameters."""
        if current_index < max(self.current_params.ema_slow, 14) + 5:
            return None
        
        lookback_data = self.market_data[:current_index + 1]
        
        closes = np.array([d["close"] for d in lookback_data])
        highs = np.array([d["high"] for d in lookback_data])
        lows = np.array([d["low"] for d in lookback_data])
        volumes = np.array([d["volume"] for d in lookback_data])
        
        # Use adaptive parameters
        ema_fast = fast_ema(closes, self.current_params.ema_fast)[-1]
        ema_slow = fast_ema(closes, self.current_params.ema_slow)[-1]
        rsi = fast_rsi(closes, self.current_params.rsi_period)[-1]
        
        volume_ma = fast_ema(volumes, 20)[-1]
        volume_ratio = volumes[-1] / volume_ma if volume_ma > 0 else 1.0
        
        atr = calculate_atr(highs, lows, closes, 14)
        atr_pct = atr / closes[-1]
        
        trend_strength = abs(ema_fast - ema_slow) / closes[-1]
        
        current_bar = lookback_data[-1]
        
        return {
            "timestamp": current_bar["timestamp"],
            "close": current_bar["close"],
            "high": current_bar["high"],
            "low": current_bar["low"],
            "volume": current_bar["volume"],
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "rsi": rsi,
            "volume_ratio": volume_ratio,
            "atr": atr,
            "atr_pct": atr_pct,
            "trend_strength": trend_strength
        }
    
    def generate_signal(self, indicators: Dict) -> Optional[str]:
        """Generate trading signal using adaptive parameters."""
        p = self.current_params  # Shorthand
        
        ema_fast = indicators["ema_fast"]
        ema_slow = indicators["ema_slow"]
        rsi = indicators["rsi"]
        volume_ratio = indicators["volume_ratio"]
        trend_strength = indicators["trend_strength"]
        
        # Apply adaptive thresholds
        if trend_strength < p.min_trend_strength:
            return None
        
        if volume_ratio < p.volume_threshold:
            return None
        
        # Long signal
        if (ema_fast > ema_slow and 
            rsi < p.rsi_overbought and 
            volume_ratio > p.volume_threshold):
            return "long"
        
        # Short signal
        elif (ema_fast < ema_slow and 
              rsi > p.rsi_oversold and 
              volume_ratio > p.volume_threshold):
            return "short"
        
        return None
    
    def should_close_position(self, indicators: Dict) -> Optional[str]:
        """Check if position should be closed using adaptive parameters."""
        if self.position == 0:
            return None
        
        current_price = indicators["close"]
        current_time = indicators["timestamp"]
        atr = indicators["atr"]
        p = self.current_params
        
        # Time-based exit
        hours_held = (current_time - self.entry_time) / (60 * 60 * 1000)
        if hours_held > p.max_hold_hours:
            return "timeout"
        
        # ATR-based stops with adaptive multipliers
        if self.position > 0:  # Long
            stop_loss = self.entry_price - (atr * p.stop_loss_atr_mult)
            take_profit = self.entry_price + (atr * p.take_profit_atr_mult)
            
            if current_price <= stop_loss:
                return "stop_loss"
            elif current_price >= take_profit:
                return "take_profit"
        
        else:  # Short
            stop_loss = self.entry_price + (atr * p.stop_loss_atr_mult)
            take_profit = self.entry_price - (atr * p.take_profit_atr_mult)
            
            if current_price >= stop_loss:
                return "stop_loss"
            elif current_price <= take_profit:
                return "take_profit"
        
        return None
    
    def execute_trade(self, action: str, indicators: Dict) -> bool:
        """Execute trade and trigger immediate parameter adaptation."""
        price = indicators["close"]
        timestamp = indicators["timestamp"]
        
        if action in ["long", "short"]:
            # Close opposite position first
            if (action == "long" and self.position < 0) or (action == "short" and self.position > 0):
                self._close_position(price, timestamp, "reverse", is_maker=False)
            
            # Open new position
            if self.position == 0:
                position_size = 1.0  # Always use 100% of balance
                self.position = position_size if action == "long" else -position_size
                self.entry_price = price
                self.entry_time = timestamp
                return True
        
        elif action:  # Close reason provided
            self._close_position(price, timestamp, action, is_maker=True)
            # Adapt parameters immediately after trade completion
            if self.trades:
                last_trade = self.trades[-1]
                self._adapt_parameters_post_trade(last_trade, indicators)
            return True
        
        return False
    
    def _close_position(self, price: float, timestamp: int, reason: str, is_maker: bool = True):
        """Close position and record trade."""
        if self.position == 0:
            return
        
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - price) / self.entry_price
        
        # Apply fees
        total_fees = 2 * self.maker_fee if is_maker else self.taker_fee + self.maker_fee
        pnl_pct -= total_fees
        
        # Record trade
        trade = {
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": price,
            "position_size": abs(self.position),
            "pnl_pct": pnl_pct,
            "pnl_usd": self.balance * abs(self.position) * pnl_pct,
            "hold_hours": (timestamp - self.entry_time) / (60 * 60 * 1000),
            "close_reason": reason,
            "parameters_used": asdict(self.current_params)
        }
        
        self.trades.append(trade)
        
        # Update balance
        self.balance *= (1 + (abs(self.position) * pnl_pct))
        
        # Reset position
        self.position = 0
        self.entry_price = 0
        self.entry_time = 0
    
    def _adapt_parameters_post_trade(self, trade_result: Dict, current_indicators: Dict):
        """Adapt parameters immediately after trade completion."""
        old_params = AdaptiveParameterSet(**asdict(self.current_params))
        
        # Get new adapted parameters
        self.current_params = self.parameter_tuner.adapt_parameters_after_trade(
            self.current_params, trade_result, current_indicators
        )
        
        # Record the adaptation
        adaptation_event = {
            'trade_id': len(self.trades),
            'timestamp': trade_result['exit_time'],
            'trigger': f"{trade_result['close_reason']} (PnL: {trade_result['pnl_pct']*100:+.2f}%)",
            'old_params': asdict(old_params),
            'new_params': asdict(self.current_params),
            'market_rsi': current_indicators['rsi'],
            'market_trend_strength': current_indicators['trend_strength'],
            'adaptation_score': self.current_params.adaptation_score
        }
        
        self.adaptation_events.append(adaptation_event)
        
        print(f"    [ADAPTED] After {trade_result['close_reason']} -> "
              f"EMA {self.current_params.ema_fast}/{self.current_params.ema_slow}, "
              f"Risk: {self.current_params.base_risk_pct:.1%}, "
              f"Score: {self.current_params.adaptation_score:+.2f}")
    
    async def run_adaptive_backtest(self, hours: int = 48) -> Dict:
        """Run adaptive backtest with immediate post-trade parameter updates."""
        print("ADAPTIVE BTC TRADING BACKTEST ENGINE")
        print("="*70)
        print("[ADAPTIVE] Immediate post-trade parameter updates")
        print("[ADAPTIVE] Market-responsive parameter evolution")
        print("[ADAPTIVE] Trade outcome-based optimization")
        print("="*70)
        
        # Fetch data
        self.market_data = await self.fetch_15min_data(hours=168)
        
        # Backtest setup
        backtest_bars = hours * 4
        if len(self.market_data) > backtest_bars:
            start_offset = len(self.market_data) - backtest_bars
            backtest_data = self.market_data[start_offset:]
            analysis_start_index = start_offset
        else:
            backtest_data = self.market_data
            analysis_start_index = 0
        
        start_time = datetime.fromtimestamp(backtest_data[0]["timestamp"] / 1000)
        end_time = datetime.fromtimestamp(backtest_data[-1]["timestamp"] / 1000)
        
        print(f"\\nADAPTIVE BACKTEST PERIOD:")
        print(f"   {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}")
        print(f"   Duration: {hours}h ({len(backtest_data)} bars)")
        print(f"   Initial Parameters: EMA {self.current_params.ema_fast}/{self.current_params.ema_slow}")
        print(f"   Base Risk: {self.current_params.base_risk_pct:.1%}")
        
        # Main trading loop
        signals_generated = 0
        parameter_adaptations = 0
        warmup_bars = 60
        
        print(f"\\nTRADING LOG:")
        print(f"{'Bar':<6} | {'Time':<11} | {'Price':<10} | {'Action':<15} | {'Pos%':<6} | {'Balance':<10} | {'Notes'}")
        print("-" * 85)
        
        for i, bar in enumerate(backtest_data):
            if i < warmup_bars:
                continue
            
            current_index = analysis_start_index + i
            indicators = self.calculate_indicators(current_index)
            
            if not indicators:
                continue
            
            current_time = datetime.fromtimestamp(bar["timestamp"] / 1000)
            action = ""
            notes = ""
            
            # Check position management
            close_reason = self.should_close_position(indicators)
            if close_reason:
                self.execute_trade(close_reason, indicators)
                action = f"CLOSE ({close_reason[:4]})"
                if self.trades:
                    last_trade = self.trades[-1]
                    notes = f"PnL: {last_trade['pnl_pct']*100:+.2f}%, {last_trade['hold_hours']:.1f}h"
                    parameter_adaptations += 1
            else:
                # Generate signals
                signal = self.generate_signal(indicators)
                if signal:
                    signals_generated += 1
                    if self.execute_trade(signal, indicators):
                        action = f"OPEN {signal.upper()}"
                        notes = f"Size: 100.0% (Full Position), RSI: {indicators['rsi']:.0f}"
            
            # Print updates
            if action or i % 8 == 0:
                position_pct = abs(self.position) * 100 if self.position != 0 else 0
                time_str = current_time.strftime('%m-%d %H:%M')
                
                print(f"{i:<6} | {time_str:<11} | ${bar['close']:<9.0f} | {action:<15} | "
                      f"{position_pct:5.1f}% | ${self.balance:<9.0f} | {notes}")
        
        # Close final position
        if self.position != 0:
            final_indicators = self.calculate_indicators(len(self.market_data) - 1)
            if final_indicators:
                self._close_position(final_indicators["close"], final_indicators["timestamp"], "final_close")
                if self.trades:
                    self._adapt_parameters_post_trade(self.trades[-1], final_indicators)
                    parameter_adaptations += 1
        
        return self._generate_adaptive_results(start_time, end_time, hours, signals_generated, parameter_adaptations)
    
    def _generate_adaptive_results(self, start_time: datetime, end_time: datetime, 
                                 hours: int, signals: int, adaptations: int) -> Dict:
        """Generate comprehensive adaptive results."""
        if not self.trades:
            return {"error": "No trades completed"}
        
        # Basic performance
        total_return_pct = ((self.balance - self.initial_balance) / self.initial_balance) * 100
        
        # Trade analysis
        winning_trades = [t for t in self.trades if t["pnl_pct"] > 0]
        losing_trades = [t for t in self.trades if t["pnl_pct"] < 0]
        
        win_rate = len(winning_trades) / len(self.trades)
        avg_win = np.mean([t["pnl_pct"] for t in winning_trades]) * 100 if winning_trades else 0
        avg_loss = np.mean([abs(t["pnl_pct"]) for t in losing_trades]) * 100 if losing_trades else 0
        
        return {
            "config": {
                "engine_type": "adaptive_post_trade",
                "period": f"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%m-%d %H:%M')}",
                "duration_hours": hours,
                "initial_parameters": {
                    "ema_fast": 20,
                    "ema_slow": 50,
                    "base_risk": 0.02
                },
                "final_parameters": asdict(self.current_params)
            },
            "performance": {
                "total_return_pct": total_return_pct / 100,  # Convert to decimal
                "final_balance": self.balance,
                "win_rate": win_rate,
                "avg_win_pct": avg_win / 100,  # Convert to decimal  
                "avg_loss_pct": avg_loss / 100  # Convert to decimal
            },
            "adaptive_metrics": {
                "total_trades": len(self.trades),
                "signals_generated": signals,
                "parameter_adaptations": adaptations,
                "adaptation_rate": adaptations / len(self.trades) if self.trades else 0,
                "final_adaptation_score": self.current_params.adaptation_score,
                "parameter_stability": self._calculate_parameter_stability()
            },
            "adaptation_events": self.adaptation_events,
            "recent_trades": self.trades[-10:] if len(self.trades) > 10 else self.trades,
            "all_trades": self.trades
        }
    
    def _calculate_parameter_stability(self) -> float:
        """Calculate how stable parameters have been throughout the backtest."""
        if len(self.adaptation_events) < 2:
            return 1.0
        
        # Calculate average parameter change magnitude
        total_change = 0.0
        changes = 0
        
        for event in self.adaptation_events:
            old_params = event['old_params']
            new_params = event['new_params']
            
            # Compare key parameters
            ema_fast_change = abs(new_params['ema_fast'] - old_params['ema_fast']) / old_params['ema_fast']
            ema_slow_change = abs(new_params['ema_slow'] - old_params['ema_slow']) / old_params['ema_slow']
            risk_change = abs(new_params['base_risk_pct'] - old_params['base_risk_pct']) / old_params['base_risk_pct']
            
            total_change += (ema_fast_change + ema_slow_change + risk_change)
            changes += 3
        
        avg_change = total_change / changes if changes > 0 else 0
        return max(0.0, 1.0 - (avg_change * 10))  # Higher score = more stable


def print_adaptive_results(results: Dict):
    """Print comprehensive adaptive results."""
    if "error" in results:
        print(f"\\nERROR: {results['error']}")
        return
    
    config = results["config"]
    perf = results["performance"] 
    adaptive = results["adaptive_metrics"]
    
    print(f"\\n{'='*70}")
    print(f"ADAPTIVE BACKTEST RESULTS")
    print(f"{'='*70}")
    
    print(f"\\nCONFIGURATION:")
    print(f"   Engine: {config['engine_type']}")
    print(f"   Period: {config['period']}")
    print(f"   Duration: {config['duration_hours']} hours")
    
    print(f"\\nPERFORMANCE:")
    print(f"   Total Return: {perf['total_return_pct']*100:+.2f}%")
    print(f"   Final Balance: ${perf['final_balance']:,.2f}")
    print(f"   Win Rate: {perf['win_rate']:.1%}")
    print(f"   Avg Win: +{perf['avg_win_pct']*100:.2f}%")
    print(f"   Avg Loss: -{perf['avg_loss_pct']*100:.2f}%")
    
    print(f"\\nADAPTIVE INTELLIGENCE:")
    print(f"   Total Trades: {adaptive['total_trades']}")
    print(f"   Parameter Adaptations: {adaptive['parameter_adaptations']}")
    print(f"   Adaptation Rate: {adaptive['adaptation_rate']:.1%}")
    print(f"   Final Adaptation Score: {adaptive['final_adaptation_score']:+.2f}")
    print(f"   Parameter Stability: {adaptive['parameter_stability']:.1%}")
    
    print(f"\\nPARAMETER EVOLUTION:")
    initial = config['initial_parameters']
    final = config['final_parameters']
    print(f"   EMA Fast: {initial['ema_fast']} → {final['ema_fast']}")
    print(f"   EMA Slow: {initial['ema_slow']} → {final['ema_slow']}")
    print(f"   Base Risk: {initial['base_risk']:.1%} → {final['base_risk_pct']:.1%}")
    print(f"   Stop Loss ATR: {final['stop_loss_atr_mult']:.1f}x")
    print(f"   Take Profit ATR: {final['take_profit_atr_mult']:.1f}x")
    
    if results["adaptation_events"]:
        print(f"\\nRECENT ADAPTATIONS:")
        print(f"   {'Trade':<6} | {'Trigger':<25} | {'EMA':<8} | {'Risk':<6} | {'Score'}")
        print("   " + "-" * 60)
        
        for event in results["adaptation_events"][-5:]:
            trade_id = event['trade_id']
            trigger = event['trigger'][:24]
            ema_change = f"{event['new_params']['ema_fast']}/{event['new_params']['ema_slow']}"
            risk = f"{event['new_params']['base_risk_pct']:.1%}"
            score = event['adaptation_score']
            
            print(f"   {trade_id:<6} | {trigger:<25} | {ema_change:<8} | {risk:<6} | {score:+.2f}")
    
    # Final assessment
    print(f"\\nASSESSMENT:")
    
    if perf['total_return_pct'] > 0.02:
        print("   [PROFITABLE] Adaptive strategy shows positive returns")
    elif perf['total_return_pct'] > -0.02:
        print("   [BREAKEVEN] Minor losses, adaptation working")
    else:
        print("   [NEEDS WORK] Significant losses despite adaptation")
    
    if adaptive['adaptation_rate'] > 0.8:
        print("   [HIGHLY ADAPTIVE] Parameters updated after most trades")
    elif adaptive['adaptation_rate'] > 0.5:
        print("   [MODERATELY ADAPTIVE] Good adaptation frequency")
    else:
        print("   [LOW ADAPTATION] Few parameter updates")


async def main():
    """Run adaptive backtest."""
    backtester = AdaptiveBacktester()
    
    try:
        results = await backtester.run_adaptive_backtest(hours=600)
        
        if results and "error" not in results:
            print_adaptive_results(results)
            
            # Save results
            with open("adaptive_backtest_results.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
            
            print(f"\\nDetailed results saved to: adaptive_backtest_results.json")
        
    except Exception as e:
        print(f"\\nBacktest failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())