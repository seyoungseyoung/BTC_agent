"""Enhanced Meta-Bandit Agent with parameter ensemble and online learning."""
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import redis.asyncio as redis
from scipy import stats

from .parameter_tuner_agent import ParameterSet


@dataclass
class ParameterPerformance:
    """Real-time performance tracking for parameter sets."""
    param_id: str
    weight: float  # Current ensemble weight
    recent_pnl: float  # Last 5-minute PnL
    risk_adjusted_pnl: float  # Risk-adjusted performance
    trade_count: int
    success_rate: float
    avg_trade_duration_ms: int
    last_signal_time: int
    consecutive_losses: int
    
    # Online learning parameters
    reward_ema: float  # Exponential moving average of rewards
    confidence: float  # Confidence in this parameter set
    
    
@dataclass
class EnsembleSignal:
    """Ensemble trading signal from multiple parameter sets."""
    signal_type: str  # "long", "short", "flat"
    confidence: float  # Weighted confidence
    price: float
    timestamp_ms: int
    contributing_params: List[Tuple[str, float, str]]  # (param_id, weight, reason)
    ensemble_method: str
    

class MetaBanditAgent:
    """Advanced ensemble agent with online parameter weighting."""
    
    def __init__(self, update_interval_ms: int = 300000, redis_url: str = "redis://localhost:6379"):  # 5 minutes
        self.update_interval_ms = update_interval_ms
        self.last_update = 0
        self.redis_url = redis_url
        self._redis_client: Optional[redis.Redis] = None
        
        # Parameter performance tracking
        self.parameter_performance: Dict[str, ParameterPerformance] = {}
        self.recent_trades: List[Dict] = []
        
        # Online learning hyperparameters
        self.learning_rate = 0.1  # η in gradient update
        self.reward_decay = 0.95  # EMA decay for rewards
        self.min_weight = 0.01    # Minimum parameter weight
        self.confidence_threshold = 0.3  # Minimum confidence to generate signals
        
        # Ensemble state
        self.current_parameters: List[ParameterSet] = []
        self.ensemble_history: List[Dict] = []
        
    async def initialize(self):
        """Initialize Redis connection."""
        self._redis_client = redis.from_url(self.redis_url)
        
    async def close(self):
        """Close Redis connection."""
        if self._redis_client:
            await self._redis_client.close()
        
    async def fetch_parameters_from_redis(self) -> Optional[List[ParameterSet]]:
        """Fetch latest top-3 parameters from Redis."""
        if not self._redis_client:
            await self.initialize()
            
        try:
            # Try to get from direct key first (fastest)
            param_data = await self._redis_client.get("current_top3_params")
            
            if param_data:
                params_list = json.loads(param_data.decode())
                parameters = [ParameterSet(**param) for param in params_list]
                return parameters
                
            # Fallback to stream
            stream_data = await self._redis_client.xrevrange("top3_params", count=1)
            
            if stream_data:
                msg_id, fields = stream_data[0]
                params_json = fields[b'parameters'].decode()
                params_list = json.loads(params_json)
                parameters = [ParameterSet(**param) for param in params_list]
                return parameters
                
            return None
            
        except Exception as e:
            print(f"Error fetching parameters from Redis: {e}")
            return None
            
    def update_parameter_sets(self, new_parameters: List[ParameterSet]):
        """Update parameter sets from ParameterTunerAgent."""
        self.current_parameters = new_parameters
        
        # Initialize performance tracking for new parameters
        for param_set in new_parameters:
            if param_set.id not in self.parameter_performance:
                self.parameter_performance[param_set.id] = ParameterPerformance(
                    param_id=param_set.id,
                    weight=1.0 / len(new_parameters),  # Equal initial weights
                    recent_pnl=0.0,
                    risk_adjusted_pnl=0.0,
                    trade_count=0,
                    success_rate=0.5,  # Neutral prior
                    avg_trade_duration_ms=60000,  # 1 minute default
                    last_signal_time=0,
                    consecutive_losses=0,
                    reward_ema=0.0,
                    confidence=0.5
                )
                
        # Remove obsolete parameters
        active_param_ids = {p.id for p in new_parameters}
        obsolete_ids = set(self.parameter_performance.keys()) - active_param_ids
        for param_id in obsolete_ids:
            del self.parameter_performance[param_id]
            
        # Normalize weights
        self._normalize_weights()
        
    async def update_parameter_sets_from_redis(self):
        """Update parameter sets by fetching from Redis."""
        new_parameters = await self.fetch_parameters_from_redis()
        if new_parameters:
            self.update_parameter_sets(new_parameters)
            print(f"Updated parameter sets from Redis: {len(new_parameters)} parameters")
        
    async def generate_ensemble_signal(self, features: Dict) -> Optional[EnsembleSignal]:
        """Generate weighted ensemble signal from all parameter sets."""
        current_time = int(time.time() * 1000)
        
        # Check for new parameters from Redis every 5 minutes
        if current_time - self.last_update > self.update_interval_ms:
            await self.update_parameter_sets_from_redis()
            self._update_online_performance()
            self.last_update = current_time
            
        if not self.current_parameters:
            return None
            
        # Generate signals from each parameter set
        param_signals = []
        total_weighted_confidence = 0.0
        
        for param_set in self.current_parameters:
            perf = self.parameter_performance.get(param_set.id)
            if not perf or perf.weight < self.min_weight:
                continue
                
            # Generate signal using parameter set
            signal = self._generate_signal_from_params(param_set, features)
            if signal and signal['confidence'] > self.confidence_threshold:
                weighted_confidence = signal['confidence'] * perf.weight * perf.confidence
                
                param_signals.append({
                    'param_id': param_set.id,
                    'signal_type': signal['signal_type'],
                    'confidence': signal['confidence'],
                    'weight': perf.weight,
                    'weighted_confidence': weighted_confidence,
                    'reason': signal['reason']
                })
                
                total_weighted_confidence += weighted_confidence
                
        if not param_signals:
            return None
            
        # Ensemble decision making
        ensemble_signal = self._combine_signals(param_signals, total_weighted_confidence)
        
        if ensemble_signal:
            # Record ensemble decision for learning
            self._record_ensemble_decision(ensemble_signal, param_signals)
            
        return ensemble_signal
        
    def _generate_signal_from_params(self, param_set: ParameterSet, features: Dict) -> Optional[Dict]:
        """Generate signal using specific parameter set."""
        current_price = features.get("current_price")
        if not current_price:
            return None
            
        # EMA-based signals
        ema_short_key = f"ema_{param_set.ema_short}"
        ema_long_key = f"ema_{param_set.ema_long}"
        
        ema_short = features.get(ema_short_key, features.get("ema_9"))  # Fallback
        ema_long = features.get(ema_long_key, features.get("ema_21"))
        
        if not (ema_short and ema_long):
            return None
            
        # RSI-based signals  
        rsi = features.get("rsi_14")
        volume_ratio = features.get("volume_ratio", 1.0)
        bb_position = features.get("bb_position", 0.5)
        
        signal_strength = 0.0
        signal_type = "flat"
        reasons = []
        
        # EMA crossover logic
        if ema_short > ema_long and current_price > ema_short:
            if volume_ratio > param_set.volume_threshold:
                signal_strength += 0.4
                signal_type = "long"
                reasons.append(f"EMA{param_set.ema_short}>{param_set.ema_long}")
                
        elif ema_short < ema_long and current_price < ema_short:
            if volume_ratio > param_set.volume_threshold:
                signal_strength += 0.4
                signal_type = "short" 
                reasons.append(f"EMA{param_set.ema_short}<{param_set.ema_long}")
                
        # RSI signals
        if rsi:
            if rsi < param_set.rsi_oversold:
                if signal_type == "long" or signal_type == "flat":
                    signal_strength += 0.3
                    signal_type = "long"
                    reasons.append(f"RSI oversold ({rsi:.1f})")
                    
            elif rsi > param_set.rsi_overbought:
                if signal_type == "short" or signal_type == "flat":
                    signal_strength += 0.3
                    signal_type = "short"
                    reasons.append(f"RSI overbought ({rsi:.1f})")
                    
        # Bollinger Bands confirmation
        if bb_position < 0.2 and signal_type == "long":
            signal_strength += 0.2
            reasons.append("BB oversold")
        elif bb_position > 0.8 and signal_type == "short":
            signal_strength += 0.2
            reasons.append("BB overbought")
            
        # Volume confirmation
        if volume_ratio > param_set.volume_threshold:
            signal_strength += 0.1
            reasons.append(f"Vol ratio {volume_ratio:.2f}")
            
        if signal_type == "flat" or signal_strength < 0.3:
            return None
            
        return {
            'signal_type': signal_type,
            'confidence': min(signal_strength, 1.0),
            'reason': " | ".join(reasons)
        }
        
    def _combine_signals(self, param_signals: List[Dict], total_weighted_confidence: float) -> Optional[EnsembleSignal]:
        """Combine signals from multiple parameter sets."""
        if total_weighted_confidence < 0.1:
            return None
            
        # Vote weighting
        long_weight = 0.0
        short_weight = 0.0
        
        contributing_params = []
        
        for signal in param_signals:
            weight_contrib = signal['weighted_confidence']
            
            if signal['signal_type'] == 'long':
                long_weight += weight_contrib
            elif signal['signal_type'] == 'short':
                short_weight += weight_contrib
                
            contributing_params.append((
                signal['param_id'],
                signal['weight'],
                signal['reason']
            ))
            
        # Determine final signal
        if long_weight > short_weight and long_weight > 0.2:
            final_signal = "long"
            final_confidence = long_weight / total_weighted_confidence
        elif short_weight > long_weight and short_weight > 0.2:
            final_signal = "short" 
            final_confidence = short_weight / total_weighted_confidence
        else:
            return None
            
        return EnsembleSignal(
            signal_type=final_signal,
            confidence=min(final_confidence, 1.0),
            price=0.0,  # Will be set by caller
            timestamp_ms=int(time.time() * 1000),
            contributing_params=contributing_params,
            ensemble_method="weighted_voting"
        )
        
    def _update_online_performance(self):
        """Update parameter performance using online gradient descent."""
        current_time = int(time.time() * 1000)
        
        # Calculate recent performance for each parameter
        recent_window_ms = 5 * 60 * 1000  # 5 minutes
        recent_trades = [
            trade for trade in self.recent_trades
            if current_time - trade['timestamp'] < recent_window_ms
        ]
        
        if not recent_trades:
            return
            
        # Group trades by parameter
        param_performance = {}
        for trade in recent_trades:
            param_id = trade.get('param_id')
            if param_id and param_id in self.parameter_performance:
                if param_id not in param_performance:
                    param_performance[param_id] = []
                param_performance[param_id].append(trade['pnl'])
                
        # Update weights using online gradient descent
        avg_reward = np.mean([trade['pnl'] for trade in recent_trades])
        
        for param_id, perf in self.parameter_performance.items():
            if param_id in param_performance:
                param_trades = param_performance[param_id]
                param_reward = np.mean(param_trades)
                
                # Risk-adjusted reward (Sharpe-like)
                if len(param_trades) > 1:
                    reward_std = np.std(param_trades)
                    risk_adjusted_reward = param_reward / max(reward_std, 0.001)
                else:
                    risk_adjusted_reward = param_reward
                    
                # Update EMA of rewards
                perf.reward_ema = (self.reward_decay * perf.reward_ema + 
                                  (1 - self.reward_decay) * risk_adjusted_reward)
                
                # Online gradient update: Δw = η * (R_i - R̄)
                reward_advantage = risk_adjusted_reward - avg_reward
                weight_update = self.learning_rate * reward_advantage
                
                perf.weight += weight_update
                perf.recent_pnl = param_reward
                perf.risk_adjusted_pnl = risk_adjusted_reward
                perf.trade_count += len(param_trades)
                
                # Update success rate
                wins = sum(1 for pnl in param_trades if pnl > 0)
                perf.success_rate = wins / len(param_trades)
                
                # Update confidence based on recent performance
                perf.confidence = 0.5 + 0.5 * np.tanh(perf.reward_ema)
                
                # Penalty for consecutive losses
                recent_losses = sum(1 for pnl in param_trades[-3:] if pnl < 0)
                if recent_losses >= 3:
                    perf.consecutive_losses += 1
                    perf.weight *= 0.8  # Reduce weight
                else:
                    perf.consecutive_losses = 0
                    
        # Apply weight constraints and normalize
        self._normalize_weights()
        
        # Adaptive learning rate
        if len(recent_trades) > 10:
            recent_volatility = np.std([trade['pnl'] for trade in recent_trades])
            if recent_volatility > 0.01:  # High volatility
                self.learning_rate *= 0.95  # Reduce learning rate
            else:
                self.learning_rate = min(0.2, self.learning_rate * 1.05)
                
    def _normalize_weights(self):
        """Normalize weights to sum to 1 and apply constraints."""
        if not self.parameter_performance:
            return
            
        # Apply minimum weight constraint
        for perf in self.parameter_performance.values():
            perf.weight = max(perf.weight, self.min_weight)
            
        # Normalize to sum to 1
        total_weight = sum(perf.weight for perf in self.parameter_performance.values())
        if total_weight > 0:
            for perf in self.parameter_performance.values():
                perf.weight /= total_weight
                
    def _record_ensemble_decision(self, ensemble_signal: EnsembleSignal, param_signals: List[Dict]):
        """Record ensemble decision for analysis."""
        self.ensemble_history.append({
            'timestamp': ensemble_signal.timestamp_ms,
            'signal_type': ensemble_signal.signal_type,
            'confidence': ensemble_signal.confidence,
            'contributing_params': len(param_signals),
            'param_weights': {s['param_id']: s['weight'] for s in param_signals}
        })
        
        # Keep only recent history
        cutoff = int(time.time() * 1000) - (24 * 60 * 60 * 1000)  # 24 hours
        self.ensemble_history = [
            h for h in self.ensemble_history if h['timestamp'] > cutoff
        ]
        
    def update_trade_result(self, param_id: str, trade_result: Dict):
        """Update performance tracking with completed trade result."""
        trade_record = {
            'param_id': param_id,
            'timestamp': int(time.time() * 1000),
            'pnl': trade_result.get('pnl', 0.0),
            'entry_price': trade_result.get('entry_price', 0.0),
            'exit_price': trade_result.get('exit_price', 0.0),
            'duration_ms': trade_result.get('duration_ms', 0),
            'signal_confidence': trade_result.get('signal_confidence', 0.0)
        }
        
        self.recent_trades.append(trade_record)
        
        # Keep only recent trades (last 24 hours)
        cutoff_time = int(time.time() * 1000) - (24 * 60 * 60 * 1000)
        self.recent_trades = [t for t in self.recent_trades if t['timestamp'] > cutoff_time]
        
    def get_performance_summary(self) -> Dict:
        """Get comprehensive performance summary."""
        if not self.parameter_performance:
            return {}
            
        param_stats = []
        for param_id, perf in self.parameter_performance.items():
            param_stats.append({
                'param_id': param_id,
                'weight': perf.weight,
                'recent_pnl': perf.recent_pnl,
                'risk_adjusted_pnl': perf.risk_adjusted_pnl,
                'trade_count': perf.trade_count,
                'success_rate': perf.success_rate,
                'confidence': perf.confidence,
                'consecutive_losses': perf.consecutive_losses,
                'reward_ema': perf.reward_ema
            })
            
        param_stats.sort(key=lambda x: x['weight'], reverse=True)
        
        return {
            'total_parameters': len(self.parameter_performance),
            'learning_rate': self.learning_rate,
            'recent_trades_count': len(self.recent_trades),
            'ensemble_decisions_count': len(self.ensemble_history),
            'parameter_stats': param_stats,
            'top_performer': param_stats[0] if param_stats else None
        }
        
    # Legacy methods for backward compatibility
    def select_strategy(self, current_features: Dict) -> Optional[str]:
        """Legacy method - use generate_ensemble_signal instead."""
        ensemble_signal = self.generate_ensemble_signal(current_features)
        if ensemble_signal and len(ensemble_signal.contributing_params) > 0:
            return ensemble_signal.contributing_params[0][0]  # Return top param ID
        return None