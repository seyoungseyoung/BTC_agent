"""Final improved backtesting engine with proper signal execution."""
import asyncio
import time
import json
import requests
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np
import numba as nb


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


class FinalBacktester:
    """Final optimized backtesting engine."""
    
    def __init__(self):
        self.initial_balance = 10000.0
        self.balance = 10000.0
        self.position = 0.0
        self.entry_price = 0.0
        self.entry_time = 0
        
        # Risk management
        self.max_hold_minutes = 30  # 최대 30분 홀딩
        self.stop_loss_pct = 0.005  # 0.5% 손절
        self.take_profit_pct = 0.008  # 0.8% 익절
        
        # Signal filtering
        self.last_signal_time = 0
        self.cooldown_minutes = 5  # 5분 쿨다운
        
        # Parameters (검증된 값들)
        self.ema_short = 9
        self.ema_long = 21
        self.rsi_period = 14
        self.volume_threshold = 1.0  # 완화된 볼륨 조건
        
        self.market_data = []
        self.trades = []
        
    async def fetch_data(self, hours: int = 12) -> List[Dict]:
        """Fetch historical data."""
        end_time = int(time.time() * 1000)
        start_time = end_time - (hours * 60 * 60 * 1000)
        
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "startTime": start_time,
            "endTime": end_time,
            "limit": 1500
        }
        
        response = requests.get(url, params=params, timeout=15)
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
        
        return data
    
    def compute_indicators(self, current_index: int) -> Optional[Dict]:
        """Compute indicators for current position."""
        if current_index < max(self.ema_long, self.rsi_period) + 5:
            return None
        
        # Use data up to current index only
        lookback = self.market_data[:current_index + 1]
        closes = np.array([d["close"] for d in lookback])
        volumes = np.array([d["volume"] for d in lookback])
        
        # Calculate indicators
        ema_short_values = fast_ema(closes, self.ema_short)
        ema_long_values = fast_ema(closes, self.ema_long)
        rsi_values = fast_rsi(closes, self.rsi_period)
        vol_ma = fast_ema(volumes, 20)
        
        current_bar = lookback[-1]
        
        return {
            "timestamp": current_bar["timestamp"],
            "close": current_bar["close"],
            "ema_short": ema_short_values[-1],
            "ema_long": ema_long_values[-1],
            "ema_short_prev": ema_short_values[-2] if len(ema_short_values) >= 2 else ema_short_values[-1],
            "ema_long_prev": ema_long_values[-2] if len(ema_long_values) >= 2 else ema_long_values[-1],
            "rsi": rsi_values[-1],
            "volume_ratio": volumes[-1] / vol_ma[-1] if vol_ma[-1] > 0 else 1.0,
        }
    
    def generate_signal(self, features: Dict) -> Optional[str]:
        """Generate trading signal with balanced conditions."""
        current_time = features["timestamp"]
        
        # Cooldown check
        if (current_time - self.last_signal_time) < (self.cooldown_minutes * 60 * 1000):
            return None
        
        ema_short = features["ema_short"]
        ema_long = features["ema_long"]
        ema_short_prev = features["ema_short_prev"]
        ema_long_prev = features["ema_long_prev"]
        rsi = features["rsi"]
        vol_ratio = features["volume_ratio"]
        
        # EMA crossover signals (primary strategy)
        ema_cross_up = ema_short > ema_long and ema_short_prev <= ema_long_prev
        ema_cross_down = ema_short < ema_long and ema_short_prev >= ema_long_prev
        
        if ema_cross_up and rsi < 75 and vol_ratio > self.volume_threshold:
            self.last_signal_time = current_time
            return "long"
            
        elif ema_cross_down and rsi > 25 and vol_ratio > self.volume_threshold:
            self.last_signal_time = current_time
            return "short"
        
        # RSI extreme signals (secondary strategy)
        elif rsi < 25 and vol_ratio > 1.2:  # 극도로 과매도
            self.last_signal_time = current_time
            return "long"
            
        elif rsi > 75 and vol_ratio > 1.2:  # 극도로 과매수
            self.last_signal_time = current_time
            return "short"
        
        return None
    
    def should_close_position(self, current_price: float, current_time: int) -> Optional[str]:
        """Check if position should be closed due to risk management."""
        if self.position == 0:
            return None
        
        # Time-based exit (max hold time)
        minutes_held = (current_time - self.entry_time) / (60 * 1000)
        if minutes_held > self.max_hold_minutes:
            return "timeout"
        
        # Stop loss and take profit
        if self.position > 0:  # Long position
            pnl_pct = (current_price - self.entry_price) / self.entry_price
            
            if pnl_pct <= -self.stop_loss_pct:
                return "stop_loss"
            elif pnl_pct >= self.take_profit_pct:
                return "take_profit"
                
        else:  # Short position
            pnl_pct = (self.entry_price - current_price) / self.entry_price
            
            if pnl_pct <= -self.stop_loss_pct:
                return "stop_loss"
            elif pnl_pct >= self.take_profit_pct:
                return "take_profit"
        
        return None
    
    def execute_signal(self, signal: str, price: float, timestamp: int) -> bool:
        """Execute trading signal."""
        executed = False
        
        # Close existing position if opposite signal
        if signal == "long" and self.position < 0:
            self._close_position(price, timestamp, "signal_reverse")
            executed = True
            
        elif signal == "short" and self.position > 0:
            self._close_position(price, timestamp, "signal_reverse")
            executed = True
        
        # Open new position if flat
        if self.position == 0:
            self.position = 1.0 if signal == "long" else -1.0
            self.entry_price = price
            self.entry_time = timestamp
            executed = True
        
        return executed
    
    def _close_position(self, exit_price: float, timestamp: int, reason: str = "signal"):
        """Close current position."""
        if self.position == 0:
            return
        
        # Calculate PnL
        if self.position > 0:
            pnl_pct = (exit_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - exit_price) / self.entry_price
        
        # Apply fees
        pnl_pct -= 0.0006  # 0.06% total fees
        
        # Record trade
        trade = {
            "entry_time": self.entry_time,
            "exit_time": timestamp,
            "side": "long" if self.position > 0 else "short",
            "entry_price": self.entry_price,
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
            "pnl_usd": self.balance * pnl_pct,
            "hold_minutes": (timestamp - self.entry_time) / (60 * 1000),
            "close_reason": reason
        }
        
        self.trades.append(trade)
        
        # Update balance
        self.balance *= (1 + pnl_pct)
        
        # Reset position
        self.position = 0
        self.entry_price = 0
        self.entry_time = 0\n    \n    async def run_backtest(self, hours: int = 12) -> Dict:\n        \"\"\"Run the final backtest.\"\"\"\n        print(f\"\\n{'='*70}\")\n        print(f\"FINAL OPTIMIZED BACKTEST - {hours}H\")\n        print(f\"{'='*70}\")\n        \n        # Fetch data\n        print(f\"Fetching {hours}h historical data from Binance...\")\n        self.market_data = await self.fetch_data(hours=hours + 2)\n        \n        # Take exactly requested hours\n        target_bars = hours * 60\n        if len(self.market_data) > target_bars:\n            self.market_data = self.market_data[-target_bars:]\n        \n        start_time = datetime.fromtimestamp(self.market_data[0][\"timestamp\"] / 1000)\n        end_time = datetime.fromtimestamp(self.market_data[-1][\"timestamp\"] / 1000)\n        \n        print(f\"SUCCESS: {len(self.market_data)} bars\")\n        print(f\"Period: {start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%Y-%m-%d %H:%M')}\")\n        print(f\"Initial Balance: ${self.initial_balance:,.2f}\")\n        print(f\"\\nRisk Management:\")\n        print(f\"  Max Hold Time: {self.max_hold_minutes} minutes\")\n        print(f\"  Stop Loss: {self.stop_loss_pct:.1%}\")\n        print(f\"  Take Profit: {self.take_profit_pct:.1%}\")\n        print(f\"  Signal Cooldown: {self.cooldown_minutes} minutes\")\n        print(f\"  Volume Threshold: {self.volume_threshold}x\")\n        \n        # Main processing loop\n        signals_generated = 0\n        risk_exits = 0\n        \n        print(f\"\\nProcessing {len(self.market_data)} bars...\")\n        print(f\"{'Bar':<6} | {'Time':<8} | {'Price':<10} | {'Action':<12} | {'Position':<8} | {'Balance':<10} | {'Notes'}\")\n        print(\"-\" * 95)\n        \n        for i in range(50, len(self.market_data)):\n            current_bar = self.market_data[i]\n            current_price = current_bar[\"close\"]\n            current_time = datetime.fromtimestamp(current_bar[\"timestamp\"] / 1000)\n            timestamp = current_bar[\"timestamp\"]\n            \n            action = \"\"\n            notes = \"\"\n            \n            # Check risk management first\n            close_reason = self.should_close_position(current_price, timestamp)\n            if close_reason:\n                self._close_position(current_price, timestamp, close_reason)\n                action = f\"CLOSE ({close_reason})\"\n                notes = f\"PnL: {self.trades[-1]['pnl_pct']*100:+.2f}%\"\n                risk_exits += 1\n            \n            # Compute indicators\n            features = self.compute_indicators(i)\n            \n            if features and not close_reason:\n                # Generate signal\n                signal = self.generate_signal(features)\n                \n                if signal:\n                    signals_generated += 1\n                    \n                    if self.execute_signal(signal, current_price, timestamp):\n                        action = f\"OPEN {signal.upper()}\"\n                        notes = f\"RSI: {features['rsi']:.1f}, Vol: {features['volume_ratio']:.1f}x\"\n            \n            # Print updates\n            if action or i % 60 == 0:  # Show action or every hour\n                position_str = f\"{self.position:+.1f}\" if self.position != 0 else \"Flat\"\n                time_str = current_time.strftime('%H:%M')\n                \n                print(f\"{i:<6} | {time_str:<8} | ${current_price:<9.2f} | {action:<12} | \"\n                      f\"{position_str:<8} | ${self.balance:<9.2f} | {notes}\")\n        \n        # Close final position\n        if self.position != 0:\n            final_price = self.market_data[-1][\"close\"]\n            self._close_position(final_price, self.market_data[-1][\"timestamp\"], \"final_close\")\n        \n        # Generate comprehensive results\n        return self._generate_final_results(start_time, end_time, signals_generated, risk_exits)\n    \n    def _generate_final_results(self, start_time: datetime, end_time: datetime, \n                               signals: int, risk_exits: int) -> Dict:\n        \"\"\"Generate final comprehensive results.\"\"\"\n        \n        if not self.trades:\n            return {\"error\": \"No trades completed\"}\n        \n        # Performance metrics\n        total_return_pct = ((self.balance - self.initial_balance) / self.initial_balance) * 100\n        \n        # Trade analysis\n        winning_trades = [t for t in self.trades if t[\"pnl_pct\"] > 0]\n        losing_trades = [t for t in self.trades if t[\"pnl_pct\"] < 0]\n        \n        win_rate = len(winning_trades) / len(self.trades)\n        avg_win = np.mean([t[\"pnl_pct\"] for t in winning_trades]) * 100 if winning_trades else 0\n        avg_loss = np.mean([abs(t[\"pnl_pct\"]) for t in losing_trades]) * 100 if losing_trades else 0\n        \n        # Risk metrics\n        returns = np.array([t[\"pnl_pct\"] for t in self.trades])\n        \n        if len(returns) > 1 and np.std(returns) > 0:\n            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365 * 24)\n        else:\n            sharpe = 0\n        \n        # Max drawdown\n        cumulative = np.cumsum(returns)\n        running_max = np.maximum.accumulate(cumulative)\n        drawdowns = running_max - cumulative\n        max_drawdown = np.max(drawdowns) * 100 if len(drawdowns) > 0 else 0\n        \n        # Close reasons analysis\n        close_reasons = {}\n        for trade in self.trades:\n            reason = trade[\"close_reason\"]\n            close_reasons[reason] = close_reasons.get(reason, 0) + 1\n        \n        # Hold time analysis\n        avg_hold_time = np.mean([t[\"hold_minutes\"] for t in self.trades])\n        \n        return {\n            \"summary\": {\n                \"period\": f\"{start_time.strftime('%Y-%m-%d %H:%M')} to {end_time.strftime('%H:%M')}\",\n                \"total_return_pct\": total_return_pct,\n                \"sharpe_ratio\": sharpe,\n                \"max_drawdown_pct\": max_drawdown,\n                \"win_rate\": win_rate,\n                \"profit_factor\": (avg_win * len(winning_trades)) / (avg_loss * len(losing_trades)) if losing_trades else float('inf'),\n                \"total_trades\": len(self.trades),\n                \"signals_generated\": signals,\n                \"risk_exits\": risk_exits,\n                \"avg_win_pct\": avg_win,\n                \"avg_loss_pct\": avg_loss,\n                \"avg_hold_minutes\": avg_hold_time\n            },\n            \"close_reasons\": close_reasons,\n            \"trades\": self.trades[-10:],  # Last 10 trades\n            \"all_trades\": self.trades  # For detailed analysis\n        }\n\n\ndef print_final_results(results: Dict):\n    \"\"\"Print comprehensive final results.\"\"\"\n    if \"error\" in results:\n        print(f\"\\nERROR: {results['error']}\")\n        return\n    \n    summary = results[\"summary\"]\n    \n    print(f\"\\n{'='*70}\")\n    print(f\"FINAL BACKTEST RESULTS\")\n    print(f\"{'='*70}\")\n    \n    print(f\"\\nPERFORMANCE:\")\n    print(f\"   Period: {summary['period']}\")\n    print(f\"   Total Return: {summary['total_return_pct']:+.2f}%\")\n    print(f\"   Win Rate: {summary['win_rate']:.1%}\")\n    print(f\"   Profit Factor: {summary['profit_factor']:.2f}\")\n    print(f\"   Sharpe Ratio: {summary['sharpe_ratio']:.2f}\")\n    print(f\"   Max Drawdown: {summary['max_drawdown_pct']:.2f}%\")\n    \n    print(f\"\\nTRADING ACTIVITY:\")\n    print(f\"   Total Trades: {summary['total_trades']}\")\n    print(f\"   Signals Generated: {summary['signals_generated']}\")\n    print(f\"   Risk Exits: {summary['risk_exits']}\")\n    print(f\"   Avg Win: +{summary['avg_win_pct']:.2f}%\")\n    print(f\"   Avg Loss: -{summary['avg_loss_pct']:.2f}%\")\n    print(f\"   Avg Hold Time: {summary['avg_hold_minutes']:.1f} minutes\")\n    \n    print(f\"\\nCLOSE REASONS:\")\n    for reason, count in results[\"close_reasons\"].items():\n        pct = (count / summary['total_trades']) * 100\n        print(f\"   {reason}: {count} ({pct:.1f}%)\")\n    \n    if results[\"trades\"]:\n        print(f\"\\nLAST 10 TRADES:\")\n        print(f\"   {'Entry':<8} | {'Exit':<8} | {'Side':<5} | {'Hold(m)':<7} | {'PnL%':<7} | {'Reason':<10}\")\n        print(\"   \" + \"-\"*60)\n        \n        for trade in results[\"trades\"]:\n            entry_time = datetime.fromtimestamp(trade[\"entry_time\"] / 1000).strftime('%H:%M')\n            exit_time = datetime.fromtimestamp(trade[\"exit_time\"] / 1000).strftime('%H:%M')\n            side = trade[\"side\"][:4].upper()\n            hold_minutes = trade[\"hold_minutes\"]\n            pnl_pct = trade[\"pnl_pct\"] * 100\n            reason = trade[\"close_reason\"][:10]\n            \n            print(f\"   {entry_time:<8} | {exit_time:<8} | {side:<5} | {hold_minutes:6.1f} | \"\n                  f\"{pnl_pct:+6.2f}% | {reason:<10}\")\n    \n    # Performance assessment\n    print(f\"\\nASSESSMENT:\")\n    if summary['total_return_pct'] > 1:\n        print(\"   ✅ PROFITABLE: Positive returns achieved!\")\n    elif summary['total_return_pct'] > -1:\n        print(\"   ⚖️ BREAKEVEN: Minor losses, needs fine-tuning\")\n    else:\n        print(\"   ❌ POOR: Significant losses, major revision needed\")\n    \n    if summary['win_rate'] > 0.5:\n        print(f\"   ✅ GOOD WIN RATE: {summary['win_rate']:.1%} success rate\")\n    elif summary['win_rate'] > 0.4:\n        print(f\"   ⚠️ MODERATE WIN RATE: {summary['win_rate']:.1%}\")\n    else:\n        print(f\"   ❌ LOW WIN RATE: {summary['win_rate']:.1%} needs improvement\")\n    \n    if summary['profit_factor'] > 1.5:\n        print(f\"   ✅ EXCELLENT RISK/REWARD: {summary['profit_factor']:.2f}x\")\n    elif summary['profit_factor'] > 1.0:\n        print(f\"   ⚠️ MARGINAL RISK/REWARD: {summary['profit_factor']:.2f}x\")\n    else:\n        print(f\"   ❌ POOR RISK/REWARD: {summary['profit_factor']:.2f}x\")\n\n\nasync def main():\n    \"\"\"Run final optimized backtest.\"\"\"\n    print(\"BTC Agent - Final Optimized Backtesting Engine\")\n    print(\"Proper Risk Management & Signal Execution\")\n    print(\"=\" * 70)\n    \n    backtester = FinalBacktester()\n    \n    try:\n        results = await backtester.run_backtest(hours=12)\n        \n        if results:\n            print_final_results(results)\n            \n            # Save results\n            with open(\"final_backtest_results.json\", \"w\") as f:\n                json.dump(results, f, indent=2, default=str)\n                \n            print(f\"\\nDetailed results saved to: final_backtest_results.json\")\n        \n    except KeyboardInterrupt:\n        print(\"\\nBacktest interrupted\")\n    except Exception as e:\n        print(f\"\\nBacktest failed: {e}\")\n        import traceback\n        traceback.print_exc()\n\n\nif __name__ == \"__main__\":\n    asyncio.run(main())"