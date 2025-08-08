"""Parameter Tuner Agent with 12h sliding window optimization."""
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numba
import numpy as np
import polars as pl
import redis.asyncio as redis
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm

# Try to import scikit-optimize, fall back to scipy if not available
try:
    from scipy.optimize import gp_minimize
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False


@dataclass
class ParameterSet:
    """Trading strategy parameter set."""
    id: str
    ema_short: int
    ema_long: int  
    rsi_period: int
    rsi_oversold: float
    rsi_overbought: float
    bb_period: int
    bb_std: float
    volume_threshold: float
    atr_period: int
    
    # Performance metrics
    score: float = 0.0
    pnl_30m: float = 0.0
    pnl_6h: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    
    
@numba.njit
def fast_backtest(
    closes: np.ndarray,
    volumes: np.ndarray,
    ema_short: int,
    ema_long: int,
    rsi_period: int,
    rsi_oversold: float,
    rsi_overbought: float,
    volume_threshold: float
) -> Tuple[float, float, float, int]:
    """Ultra-fast backtest using numba JIT compilation."""
    n = len(closes)
    if n < max(ema_long, rsi_period) + 10:
        return 0.0, 0.0, 0.0, 0
        
    # Calculate EMAs
    ema_s = np.empty(n)
    ema_l = np.empty(n)
    
    # Initialize EMAs
    alpha_s = 2.0 / (ema_short + 1)
    alpha_l = 2.0 / (ema_long + 1)
    
    ema_s[0] = closes[0]
    ema_l[0] = closes[0]
    
    for i in range(1, n):
        ema_s[i] = alpha_s * closes[i] + (1 - alpha_s) * ema_s[i-1]
        ema_l[i] = alpha_l * closes[i] + (1 - alpha_l) * ema_l[i-1]
        
    # Calculate RSI
    rsi = np.empty(n)
    rsi[:rsi_period] = 50.0  # Default RSI
    
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    
    avg_gain = np.mean(gains[:rsi_period-1])
    avg_loss = np.mean(losses[:rsi_period-1])
    
    for i in range(rsi_period, n):
        idx = i - 1  # deltas index
        avg_gain = (avg_gain * (rsi_period - 1) + max(0.0, deltas[idx])) / rsi_period
        avg_loss = (avg_loss * (rsi_period - 1) + max(0.0, -deltas[idx])) / rsi_period
        
        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
            
    # Volume filter
    vol_avg = np.mean(volumes[:20]) if n > 20 else np.mean(volumes)
    
    # Trading simulation
    position = 0.0  # 0 = flat, 1 = long, -1 = short  
    trades = []
    entry_price = 0.0
    
    maker_fee = 0.0002  # 0.02%
    taker_fee = 0.0004  # 0.04%
    
    for i in range(max(ema_long, rsi_period) + 5, n - 1):
        current_price = closes[i]
        current_vol_ratio = volumes[i] / vol_avg if vol_avg > 0 else 1.0
        
        signal = 0
        
        # EMA crossover + RSI + volume filter
        if (ema_s[i] > ema_l[i] and 
            ema_s[i-1] <= ema_l[i-1] and 
            rsi[i] < 70 and 
            current_vol_ratio > volume_threshold):
            signal = 1  # Long
            
        elif (ema_s[i] < ema_l[i] and 
              ema_s[i-1] >= ema_l[i-1] and 
              rsi[i] > 30 and 
              current_vol_ratio > volume_threshold):
            signal = -1  # Short
            
        elif rsi[i] < rsi_oversold and current_vol_ratio > volume_threshold:
            signal = 1  # RSI oversold long
            
        elif rsi[i] > rsi_overbought and current_vol_ratio > volume_threshold:
            signal = -1  # RSI overbought short
            
        # Position management
        if signal != 0 and position == 0:
            # Enter position
            position = signal
            entry_price = current_price
            
        elif position != 0 and signal == -position:
            # Exit position (opposite signal)
            exit_price = current_price
            
            if position == 1:  # Close long
                pnl = (exit_price - entry_price) / entry_price
                pnl -= (maker_fee + taker_fee)  # Entry + exit fees
            else:  # Close short
                pnl = (entry_price - exit_price) / entry_price  
                pnl -= (maker_fee + taker_fee)
                
            trades.append(pnl)
            position = 0.0
            entry_price = 0.0
            
    # Calculate performance metrics
    if len(trades) == 0:
        return 0.0, 0.0, 0.0, 0
        
    total_pnl = sum(trades)
    cumulative = np.cumsum(trades)
    
    # Calculate max drawdown
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = running_max - cumulative
    max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0.0
    
    # Calculate Sharpe ratio (annualized)
    if len(trades) > 1:
        returns_std = np.std(trades)
        if returns_std > 0:
            sharpe = np.mean(trades) / returns_std * np.sqrt(365 * 24 * 60)  # Annualized
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0
        
    return total_pnl, max_drawdown, sharpe, len(trades)


class ParameterTunerAgent:
    """12-hour sliding window parameter optimization agent."""
    
    def __init__(self, optimization_interval_ms: int = 60000, redis_url: str = "redis://localhost:6379"):  # 1 minute
        self.optimization_interval_ms = optimization_interval_ms
        self.last_optimization = 0
        self.redis_url = redis_url
        self._redis_client: Optional[redis.Redis] = None
        
        # Parameter search space
        self.search_space = [
            (7, 21),      # ema_short
            (21, 50),     # ema_long  
            (10, 20),     # rsi_period
            (20.0, 35.0), # rsi_oversold
            (65.0, 80.0), # rsi_overbought
            (15, 25),     # bb_period
            (1.5, 2.5),   # bb_std
            (1.2, 2.0),   # volume_threshold
            (10, 20)      # atr_period
        ]
        
        # Historical data for optimization
        self.kline_history: List[Dict] = []
        self.max_history = 720  # 12 hours of 1-minute bars
        
        # Current best parameters
        self.top_parameters: List[ParameterSet] = []
        self.optimization_history: List[Dict] = []
        
    async def initialize(self):
        """Initialize Redis connection."""
        self._redis_client = redis.from_url(self.redis_url)
        
    async def close(self):
        """Close Redis connection."""
        if self._redis_client:
            await self._redis_client.close()
        
    async def fetch_kline_data_from_redis(self) -> Optional[List[Dict]]:
        """Fetch latest 12h kline data from Redis."""
        if not self._redis_client:
            await self.initialize()
            
        try:
            # Get latest 720 kline records from Redis stream
            stream_data = await self._redis_client.xrevrange(
                "binance:btcusdt@kline_1m", 
                count=self.max_history
            )
            
            if not stream_data:
                return None
                
            kline_history = []
            for msg_id, fields in stream_data:
                # Parse data field which contains JSON
                data = json.loads(fields[b'data'].decode())
                
                kline_history.append({
                    'timestamp': int(data['T']),  # Close time
                    'open': float(data['o']),
                    'high': float(data['h']),
                    'low': float(data['l']),
                    'close': float(data['c']),
                    'volume': float(data['v'])
                })
                
            # Reverse to get chronological order (oldest first)
            kline_history.reverse()
            self.kline_history = kline_history
            
            return kline_history
            
        except Exception as e:
            print(f"Error fetching kline data from Redis: {e}")
            return None
            
    def update_kline_data(self, kline_data: List[Dict]):
        """Update historical kline data for optimization (legacy method)."""
        for kline in kline_data:
            self.kline_history.append({
                'timestamp': int(kline['t']),
                'open': float(kline['o']),
                'high': float(kline['h']),
                'low': float(kline['l']),
                'close': float(kline['c']),
                'volume': float(kline['v'])
            })
            
        # Keep only last 12 hours
        if len(self.kline_history) > self.max_history:
            self.kline_history = self.kline_history[-self.max_history:]
            
    def should_optimize(self) -> bool:
        """Check if it's time to run optimization."""
        current_time = int(time.time() * 1000)
        return (current_time - self.last_optimization > self.optimization_interval_ms and
                len(self.kline_history) >= 200)  # Minimum data requirement
                
    async def optimize_parameters(self) -> Optional[List[ParameterSet]]:
        """Run Bayesian optimization to find best parameters."""
        if not self.should_optimize():
            return None
            
        start_time = time.perf_counter()
        
        try:
            # Fetch latest data from Redis
            await self.fetch_kline_data_from_redis()
            
            if not self.kline_history:
                print("No kline data available for optimization")
                return None
            
            # Convert to arrays for numba processing
            kline_df = pl.DataFrame(self.kline_history)
            closes = kline_df["close"].to_numpy()
            volumes = kline_df["volume"].to_numpy()
            
            if len(closes) < 100:
                return None
                
            # Objective function for optimization
            def objective(params):
                ema_short, ema_long, rsi_period, rsi_oversold, rsi_overbought, bb_period, bb_std, volume_threshold, atr_period = params
                
                # Ensure parameter constraints
                if ema_short >= ema_long:
                    return 1000  # Large penalty
                    
                try:
                    total_pnl, max_drawdown, sharpe, num_trades = fast_backtest(
                        closes, volumes, 
                        int(ema_short), int(ema_long), int(rsi_period),
                        rsi_oversold, rsi_overbought, volume_threshold
                    )
                    
                    # Calculate score (minimize negative score)
                    if num_trades < 5:  # Not enough trades
                        return 1000
                        
                    # Score function: 0.6*PnL_6h + 0.4*Sharpe - 0.2*DD
                    recent_bars = min(360, len(closes))  # Last 6 hours
                    recent_closes = closes[-recent_bars:]
                    recent_volumes = volumes[-recent_bars:]
                    
                    pnl_6h, _, _, _ = fast_backtest(
                        recent_closes, recent_volumes,
                        int(ema_short), int(ema_long), int(rsi_period),
                        rsi_oversold, rsi_overbought, volume_threshold
                    )
                    
                    score = 0.6 * pnl_6h + 0.4 * sharpe - 0.2 * max_drawdown
                    return -score  # Minimize negative score
                    
                except Exception:
                    return 1000
                    
            # Run optimization (Bayesian if available, otherwise differential evolution)
            n_calls = min(30, 50) if len(self.optimization_history) < 5 else min(20, 30)
            
            if HAS_SKOPT:
                # Use scikit-optimize Bayesian optimization
                result = gp_minimize(
                    objective,
                    self.search_space,
                    n_calls=n_calls,
                    acq_func="EI",
                    random_state=int(time.time()) % 10000
                )
            else:
                # Use scipy differential evolution as fallback
                bounds = [(s[0], s[1]) for s in self.search_space]
                
                result = differential_evolution(
                    objective,
                    bounds,
                    maxiter=n_calls,
                    popsize=5,
                    seed=int(time.time()) % 10000
                )
                
                # Mimic gp_minimize result structure
                class SimpleResult:
                    def __init__(self, x, fun):
                        self.x = x
                        self.fun = fun
                        
                result = SimpleResult(result.x, result.fun)
            
            # Generate top parameter sets
            top_params = []
            
            # Add best result
            best_params = result.x
            param_set = ParameterSet(
                id=f"opt_{int(time.time())}_{0}",
                ema_short=int(best_params[0]),
                ema_long=int(best_params[1]),
                rsi_period=int(best_params[2]), 
                rsi_oversold=best_params[3],
                rsi_overbought=best_params[4],
                bb_period=int(best_params[5]),
                bb_std=best_params[6],
                volume_threshold=best_params[7],
                atr_period=int(best_params[8])
            )
            
            # Evaluate the parameter set
            total_pnl, max_dd, sharpe, num_trades = fast_backtest(
                closes, volumes,
                param_set.ema_short, param_set.ema_long, param_set.rsi_period,
                param_set.rsi_oversold, param_set.rsi_overbought, param_set.volume_threshold
            )
            
            param_set.score = -result.fun
            param_set.pnl_6h = total_pnl
            param_set.max_drawdown = max_dd
            param_set.sharpe_ratio = sharpe
            param_set.total_trades = num_trades
            
            top_params.append(param_set)
            
            # Generate variations of the best parameter (noise injection)
            for i in range(2):
                noise_params = best_params.copy()
                
                # Add ±10% noise to each parameter
                for j in range(len(noise_params)):
                    param_range = self.search_space[j]
                    param_width = param_range[1] - param_range[0]
                    noise = np.random.normal(0, param_width * 0.05)  # 5% std
                    
                    noise_params[j] = np.clip(
                        noise_params[j] + noise,
                        param_range[0],
                        param_range[1]
                    )
                    
                variation_set = ParameterSet(
                    id=f"opt_{int(time.time())}_{i+1}",
                    ema_short=int(noise_params[0]),
                    ema_long=int(noise_params[1]),
                    rsi_period=int(noise_params[2]),
                    rsi_oversold=noise_params[3],
                    rsi_overbought=noise_params[4],
                    bb_period=int(noise_params[5]),
                    bb_std=noise_params[6],
                    volume_threshold=noise_params[7],
                    atr_period=int(noise_params[8])
                )
                
                # Evaluate variation
                var_pnl, var_dd, var_sharpe, var_trades = fast_backtest(
                    closes, volumes,
                    variation_set.ema_short, variation_set.ema_long, variation_set.rsi_period,
                    variation_set.rsi_oversold, variation_set.rsi_overbought, variation_set.volume_threshold
                )
                
                variation_set.score = 0.6 * var_pnl + 0.4 * var_sharpe - 0.2 * var_dd
                variation_set.pnl_6h = var_pnl
                variation_set.max_drawdown = var_dd
                variation_set.sharpe_ratio = var_sharpe
                variation_set.total_trades = var_trades
                
                top_params.append(variation_set)
                
            # Sort by score and keep top 3
            top_params.sort(key=lambda x: x.score, reverse=True)
            self.top_parameters = top_params[:3]
            
            optimization_time = (time.perf_counter() - start_time) * 1000
            
            # Store optimization result
            opt_result = {
                'timestamp': int(time.time() * 1000),
                'optimization_time_ms': optimization_time,
                'data_points': len(closes),
                'n_calls': n_calls,
                'best_score': self.top_parameters[0].score,
                'parameters': [asdict(p) for p in self.top_parameters]
            }
            
            self.optimization_history.append(opt_result)
            self.last_optimization = int(time.time() * 1000)
            
            # Publish to Redis
            await self._publish_parameters_to_redis(self.top_parameters)
            
            # Log results
            print(f"Parameter optimization completed in {optimization_time:.1f}ms")
            for i, param in enumerate(self.top_parameters):
                print(f"  #{i+1}: Score={param.score:.4f}, PnL_6h={param.pnl_6h:.4f}, Sharpe={param.sharpe_ratio:.3f}")
                
            return self.top_parameters
            
        except Exception as e:
            print(f"Parameter optimization failed: {e}")
            return None
            
    async def _publish_parameters_to_redis(self, parameters: List[ParameterSet]):
        """Publish top parameters to Redis for MetaBanditAgent consumption."""
        if not self._redis_client or not parameters:
            return
            
        try:
            # Serialize parameters
            param_data = [asdict(param) for param in parameters]
            
            # Publish to Redis stream for real-time consumption
            await self._redis_client.xadd(
                "top3_params",
                {
                    "timestamp": int(time.time() * 1000),
                    "optimization_time_ms": time.time() * 1000 - self.last_optimization,
                    "parameters": json.dumps(param_data),
                    "data_length": len(self.kline_history),
                    "best_score": parameters[0].score
                },
                maxlen=100  # Keep last 100 parameter updates
            )
            
            # Also store as JSON key for immediate access
            await self._redis_client.set(
                "current_top3_params",
                json.dumps(param_data),
                ex=300  # Expire in 5 minutes
            )
            
            print(f"Published {len(parameters)} parameter sets to Redis")
            
        except Exception as e:
            print(f"Error publishing parameters to Redis: {e}")
            
    def get_current_top_parameters(self) -> List[ParameterSet]:
        """Get current top parameters without optimization."""
        return self.top_parameters
        
    def get_optimization_stats(self) -> Dict:
        """Get optimization performance statistics."""
        if not self.optimization_history:
            return {}
            
        recent_opts = self.optimization_history[-10:]  # Last 10 optimizations
        avg_time = np.mean([opt['optimization_time_ms'] for opt in recent_opts])
        
        return {
            'total_optimizations': len(self.optimization_history),
            'last_optimization_time': self.last_optimization,
            'avg_optimization_time_ms': avg_time,
            'data_history_length': len(self.kline_history),
            'current_top_count': len(self.top_parameters),
            'best_current_score': self.top_parameters[0].score if self.top_parameters else 0
        }