"""MonitorAgent - Monitoring, alerting, and LLM-powered reporting."""

import asyncio
import json
import time
import aiohttp
import redis.asyncio as redis
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
from enum import Enum

from ..base_agent import BaseAgent


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    EMERGENCY = "EMERGENCY"


class MonitorAgent(BaseAgent):
    """Comprehensive monitoring with Slack/Telegram alerts and LLM summaries."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Monitor", config)
        self.redis_client = None
        self.rest_session = None
        
        # Configuration
        self.redis_url = self.config.get("redis_url", "redis://localhost:6379")
        
        # Notification settings
        self.slack_webhook = self.config.get("slack_webhook", "")
        self.slack_enabled = bool(self.slack_webhook)
        self.telegram_bot_token = self.config.get("telegram_bot_token", "")
        self.telegram_chat_id = self.config.get("telegram_chat_id", "")
        self.telegram_enabled = bool(self.telegram_bot_token and self.telegram_chat_id)
        
        # LLM settings for summaries
        self.use_llm_summaries = self.config.get("use_llm_summaries", True)
        self.llm_api_key = self.config.get("llm_api_key", "")
        self.llm_model = self.config.get("llm_model", "gpt-3.5-turbo")
        self.summary_interval_minutes = self.config.get("summary_interval", 60)
        
        # Alert thresholds
        self.alert_thresholds = self.config.get("alert_thresholds", {
            "drawdown_pct": 5.0,
            "latency_ms": 500,
            "slippage_bps": 10.0,
            "consecutive_losses": 3,
            "error_rate_pct": 5.0
        })
        
        # Monitoring data
        self.system_metrics = {}
        self.trading_metrics = {}
        self.alerts_history = []
        self.last_summary_time = datetime.now()
        
        # Alert rate limiting
        self.alert_cooldown = {}  # Alert type -> last sent time
        self.alert_cooldown_seconds = 300  # 5 minutes between same alerts
        
    async def start(self) -> None:
        """Initialize monitoring systems."""
        try:
            self.redis_client = redis.from_url(self.redis_url)
            await self.redis_client.ping()
            self.logger.info("MonitorAgent connected to Redis")
            
            self.rest_session = aiohttp.ClientSession()
            
            # Test notification channels
            await self._test_notification_channels()
            
            # Start monitoring loops
            asyncio.create_task(self._monitor_system_health())
            asyncio.create_task(self._monitor_trading_performance())
            asyncio.create_task(self._monitor_risk_events())
            asyncio.create_task(self._generate_periodic_summaries())
            
        except Exception as e:
            self.logger.error(f"Failed to start MonitorAgent: {e}")
            raise
            
    async def stop(self) -> None:
        """Clean shutdown."""
        self.is_running = False
        
        # Send shutdown notification
        await self._send_alert(
            AlertSeverity.INFO,
            "System Shutdown",
            "BTC Agent monitoring system shutting down gracefully"
        )
        
        if self.rest_session:
            await self.rest_session.close()
            
        if self.redis_client:
            await self.redis_client.close()
            
        self.logger.info("MonitorAgent stopped")
        
    async def process(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process monitoring events and metrics."""
        try:
            event_type = data.get("event_type", "unknown")
            
            if event_type == "metric_update":
                await self._update_metrics(data)
            elif event_type == "alert":
                await self._handle_alert(data)
            elif event_type == "report_request":
                await self._generate_report(data)
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error processing monitoring event: {e}")
            return None
            
    async def _test_notification_channels(self) -> None:
        """Test notification channels on startup."""
        test_message = "BTC Agent monitoring system initialized successfully"
        
        if self.slack_enabled:
            success = await self._send_slack_message(test_message, ":robot_face:")
            if success:
                self.logger.info("Slack notifications enabled")
            else:
                self.logger.warning("Slack webhook test failed")
                self.slack_enabled = False
                
        if self.telegram_enabled:
            success = await self._send_telegram_message(test_message)
            if success:
                self.logger.info("Telegram notifications enabled")
            else:
                self.logger.warning("Telegram bot test failed")
                self.telegram_enabled = False
                
    async def _monitor_system_health(self) -> None:
        """Monitor overall system health."""
        while self.is_running:
            try:
                # Collect agent statuses
                agents = ["DataFeed", "Feature", "Alpha", "Execution", "Risk"]
                agent_statuses = {}
                
                for agent in agents:
                    # Check if agent is responding
                    status_key = f"agent:{agent.lower()}:status"
                    try:
                        status = await self.redis_client.get(status_key)
                        agent_statuses[agent] = "healthy" if status else "unknown"
                    except:
                        agent_statuses[agent] = "error"
                        
                # Check Redis connection
                try:
                    await self.redis_client.ping()
                    redis_status = "healthy"
                except:
                    redis_status = "error"
                    await self._send_alert(
                        AlertSeverity.CRITICAL,
                        "Redis Connection Lost",
                        "Cannot connect to Redis server"
                    )
                    
                # Update system metrics
                self.system_metrics = {
                    "timestamp": datetime.now(),
                    "agents": agent_statuses,
                    "redis": redis_status,
                    "uptime_hours": (datetime.now() - self.last_update).total_seconds() / 3600
                }
                
                # Check for unhealthy agents
                unhealthy_agents = [
                    agent for agent, status in agent_statuses.items() 
                    if status != "healthy"
                ]
                
                if unhealthy_agents:
                    await self._send_alert(
                        AlertSeverity.WARNING,
                        "Agent Health Warning",
                        f"Unhealthy agents detected: {', '.join(unhealthy_agents)}"
                    )
                    
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except Exception as e:
                self.logger.error(f"Error monitoring system health: {e}")
                await asyncio.sleep(60)
                
    async def _monitor_trading_performance(self) -> None:
        """Monitor trading performance metrics."""
        while self.is_running:
            try:
                # Get execution metrics
                exec_metrics = await self._get_latest_metrics("execution:metrics")
                
                if exec_metrics:
                    # Check slippage
                    avg_slippage = exec_metrics.get("slippage_stats", {}).get("slippage", {}).get("mean_bps", 0)
                    if abs(avg_slippage) > self.alert_thresholds["slippage_bps"]:
                        await self._send_alert(
                            AlertSeverity.WARNING,
                            "High Slippage Detected",
                            f"Average slippage: {avg_slippage:.2f} bps (threshold: {self.alert_thresholds['slippage_bps']} bps)"
                        )
                        
                    # Check latency
                    avg_latency = exec_metrics.get("slippage_stats", {}).get("latency", {}).get("mean_ms", 0)
                    if avg_latency > self.alert_thresholds["latency_ms"]:
                        await self._send_alert(
                            AlertSeverity.WARNING,
                            "High Latency Detected",
                            f"Average latency: {avg_latency:.1f} ms (threshold: {self.alert_thresholds['latency_ms']} ms)"
                        )
                        
                # Get risk metrics
                risk_metrics = await self._get_latest_metrics("risk:metrics")
                
                if risk_metrics:
                    # Check drawdown
                    drawdown_pct = risk_metrics.get("portfolio", {}).get("current_drawdown", 0) * 100
                    if drawdown_pct > self.alert_thresholds["drawdown_pct"]:
                        await self._send_alert(
                            AlertSeverity.CRITICAL,
                            "High Drawdown Alert",
                            f"Current drawdown: {drawdown_pct:.2f}% (threshold: {self.alert_thresholds['drawdown_pct']}%)"
                        )
                        
                    # Check consecutive losses
                    consecutive_losses = risk_metrics.get("risk_metrics", {}).get("consecutive_losses", 0)
                    if consecutive_losses >= self.alert_thresholds["consecutive_losses"]:
                        await self._send_alert(
                            AlertSeverity.WARNING,
                            "Consecutive Losses Alert",
                            f"Consecutive losses: {consecutive_losses} (threshold: {self.alert_thresholds['consecutive_losses']})"
                        )
                        
                    # Check circuit breaker
                    if risk_metrics.get("circuit_breaker_active"):
                        await self._send_alert(
                            AlertSeverity.EMERGENCY,
                            "CIRCUIT BREAKER ACTIVATED",
                            "Trading halted due to risk limits"
                        )
                        
                # Update trading metrics
                self.trading_metrics = {
                    "timestamp": datetime.now(),
                    "slippage_bps": avg_slippage if exec_metrics else 0,
                    "latency_ms": avg_latency if exec_metrics else 0,
                    "drawdown_pct": drawdown_pct if risk_metrics else 0,
                    "consecutive_losses": consecutive_losses if risk_metrics else 0
                }
                
                await asyncio.sleep(60)  # Check every minute
                
            except Exception as e:
                self.logger.error(f"Error monitoring trading performance: {e}")
                await asyncio.sleep(60)
                
    async def _monitor_risk_events(self) -> None:
        """Monitor risk events stream."""
        while self.is_running:
            try:
                # Read from risk events stream
                result = await self.redis_client.xread(
                    {"risk:events": "$"},
                    count=10,
                    block=1000
                )
                
                for stream_name, messages in result:
                    for message_id, fields in messages:
                        event_data = json.loads(fields[b"data"].decode())
                        
                        # Process risk event
                        event_type = event_data.get("type")
                        severity = event_data.get("severity", "INFO")
                        
                        if severity in ["CRITICAL", "EMERGENCY"]:
                            await self._send_alert(
                                AlertSeverity[severity],
                                f"Risk Event: {event_type}",
                                event_data.get("message", "")
                            )
                            
            except Exception as e:
                self.logger.error(f"Error monitoring risk events: {e}")
                await asyncio.sleep(5)
                
    async def _generate_periodic_summaries(self) -> None:
        """Generate periodic LLM-powered summaries."""
        while self.is_running:
            try:
                await asyncio.sleep(self.summary_interval_minutes * 60)
                
                if self.use_llm_summaries and self.llm_api_key:
                    summary = await self._generate_llm_summary()
                    if summary:
                        await self._send_alert(
                            AlertSeverity.INFO,
                            "Hourly Trading Summary",
                            summary,
                            use_markdown=True
                        )
                else:
                    # Generate basic summary without LLM
                    summary = await self._generate_basic_summary()
                    await self._send_alert(
                        AlertSeverity.INFO,
                        "Hourly Trading Summary",
                        summary,
                        use_markdown=True
                    )
                    
                self.last_summary_time = datetime.now()
                
            except Exception as e:
                self.logger.error(f"Error generating periodic summary: {e}")
                
    async def _generate_llm_summary(self) -> Optional[str]:
        """Generate LLM-powered trading summary."""
        try:
            # Collect data for summary
            data = {
                "period": f"{self.summary_interval_minutes} minutes",
                "system_metrics": self.system_metrics,
                "trading_metrics": self.trading_metrics,
                "alerts_count": len([a for a in self.alerts_history if 
                                   a["timestamp"] > self.last_summary_time]),
                "top_alerts": self.alerts_history[-5:] if self.alerts_history else []
            }
            
            # Prepare prompt
            prompt = f"""
            Generate a concise trading system summary for the last {self.summary_interval_minutes} minutes:
            
            System Status:
            - Agents: {data['system_metrics'].get('agents', {})}
            - Uptime: {data['system_metrics'].get('uptime_hours', 0):.1f} hours
            
            Trading Performance:
            - Average Slippage: {data['trading_metrics'].get('slippage_bps', 0):.2f} bps
            - Average Latency: {data['trading_metrics'].get('latency_ms', 0):.1f} ms
            - Current Drawdown: {data['trading_metrics'].get('drawdown_pct', 0):.2f}%
            - Consecutive Losses: {data['trading_metrics'].get('consecutive_losses', 0)}
            
            Alerts: {data['alerts_count']} alerts triggered
            
            Provide:
            1. Overall system health assessment
            2. Key performance highlights
            3. Risk concerns if any
            4. Recommended actions
            
            Keep it under 200 words and use bullet points.
            """
            
            # Call LLM API (placeholder - would use actual API)
            if self.llm_model == "gpt-3.5-turbo":
                # OpenAI API call would go here
                summary = await self._call_openai_api(prompt)
            else:
                # Other LLM API calls
                summary = None
                
            return summary
            
        except Exception as e:
            self.logger.error(f"Error generating LLM summary: {e}")
            return None
            
    async def _generate_basic_summary(self) -> str:
        """Generate basic summary without LLM."""
        try:
            # Get recent metrics
            exec_metrics = await self._get_latest_metrics("execution:metrics")
            risk_metrics = await self._get_latest_metrics("risk:metrics")
            
            summary_lines = [
                f"**Period**: Last {self.summary_interval_minutes} minutes",
                "",
                "**System Health**:",
            ]
            
            # Add agent statuses
            for agent, status in self.system_metrics.get("agents", {}).items():
                emoji = "✅" if status == "healthy" else "⚠️"
                summary_lines.append(f"  {emoji} {agent}: {status}")
                
            summary_lines.extend([
                "",
                "**Trading Performance**:",
                f"  • Slippage: {self.trading_metrics.get('slippage_bps', 0):.2f} bps",
                f"  • Latency: {self.trading_metrics.get('latency_ms', 0):.1f} ms",
                f"  • Drawdown: {self.trading_metrics.get('drawdown_pct', 0):.2f}%",
                ""
            ])
            
            if exec_metrics:
                quality_score = exec_metrics.get("execution_quality", {})
                summary_lines.append(
                    f"**Execution Quality**: {quality_score.get('grade', 'N/A')} "
                    f"({quality_score.get('score', 0):.1f}/100)"
                )
                
            if risk_metrics:
                risk_level = risk_metrics.get("risk_metrics", {}).get("risk_level", "UNKNOWN")
                summary_lines.append(f"**Risk Level**: {risk_level}")
                
            # Add alerts summary
            recent_alerts = len([a for a in self.alerts_history if 
                               a["timestamp"] > self.last_summary_time])
            if recent_alerts > 0:
                summary_lines.extend([
                    "",
                    f"**Alerts**: {recent_alerts} alerts in the last period"
                ])
                
            return "\n".join(summary_lines)
            
        except Exception as e:
            self.logger.error(f"Error generating basic summary: {e}")
            return "Error generating summary"
            
    async def _send_alert(
        self, 
        severity: AlertSeverity, 
        title: str, 
        message: str,
        use_markdown: bool = False
    ) -> None:
        """Send alert to configured channels."""
        try:
            # Check rate limiting
            alert_key = f"{severity.value}:{title}"
            if alert_key in self.alert_cooldown:
                time_since_last = (datetime.now() - self.alert_cooldown[alert_key]).total_seconds()
                if time_since_last < self.alert_cooldown_seconds:
                    return  # Skip due to cooldown
                    
            # Update cooldown
            self.alert_cooldown[alert_key] = datetime.now()
            
            # Store in history
            self.alerts_history.append({
                "timestamp": datetime.now(),
                "severity": severity.value,
                "title": title,
                "message": message
            })
            
            # Maintain history size
            if len(self.alerts_history) > 1000:
                self.alerts_history = self.alerts_history[-1000:]
                
            # Format message based on severity
            if severity == AlertSeverity.EMERGENCY:
                formatted_title = f"🚨 **EMERGENCY** 🚨 {title}"
            elif severity == AlertSeverity.CRITICAL:
                formatted_title = f"🔴 **CRITICAL** - {title}"
            elif severity == AlertSeverity.WARNING:
                formatted_title = f"⚠️ **WARNING** - {title}"
            else:
                formatted_title = f"ℹ️ {title}"
                
            # Send to Slack
            if self.slack_enabled:
                await self._send_slack_message(
                    f"{formatted_title}\n{message}",
                    self._get_slack_emoji(severity)
                )
                
            # Send to Telegram
            if self.telegram_enabled:
                await self._send_telegram_message(
                    f"{formatted_title}\n\n{message}",
                    use_markdown
                )
                
            # Log locally
            log_method = {
                AlertSeverity.EMERGENCY: self.logger.critical,
                AlertSeverity.CRITICAL: self.logger.error,
                AlertSeverity.WARNING: self.logger.warning,
                AlertSeverity.INFO: self.logger.info
            }
            log_method[severity](f"{title}: {message}")
            
        except Exception as e:
            self.logger.error(f"Error sending alert: {e}")
            
    async def _send_slack_message(self, text: str, emoji: str = ":chart_with_upwards_trend:") -> bool:
        """Send message to Slack webhook."""
        try:
            payload = {
                "text": text,
                "icon_emoji": emoji,
                "username": "BTC Agent Monitor"
            }
            
            async with self.rest_session.post(
                self.slack_webhook,
                json=payload,
                timeout=10
            ) as response:
                return response.status == 200
                
        except Exception as e:
            self.logger.error(f"Error sending Slack message: {e}")
            return False
            
    async def _send_telegram_message(self, text: str, use_markdown: bool = False) -> bool:
        """Send message to Telegram bot."""
        try:
            url = f"https://api.telegram.org/bot{self.telegram_bot_token}/sendMessage"
            
            payload = {
                "chat_id": self.telegram_chat_id,
                "text": text,
                "parse_mode": "Markdown" if use_markdown else None
            }
            
            async with self.rest_session.post(
                url,
                json=payload,
                timeout=10
            ) as response:
                return response.status == 200
                
        except Exception as e:
            self.logger.error(f"Error sending Telegram message: {e}")
            return False
            
    def _get_slack_emoji(self, severity: AlertSeverity) -> str:
        """Get Slack emoji for severity level."""
        return {
            AlertSeverity.EMERGENCY: ":rotating_light:",
            AlertSeverity.CRITICAL: ":red_circle:",
            AlertSeverity.WARNING: ":warning:",
            AlertSeverity.INFO: ":information_source:"
        }.get(severity, ":speech_balloon:")
        
    async def _get_latest_metrics(self, stream_name: str) -> Optional[Dict[str, Any]]:
        """Get latest metrics from a stream."""
        try:
            result = await self.redis_client.xrevrange(stream_name, count=1)
            if result:
                message_id, fields = result[0]
                return json.loads(fields[b"metrics"].decode())
        except Exception as e:
            self.logger.error(f"Error getting metrics from {stream_name}: {e}")
        return None
        
    async def _call_openai_api(self, prompt: str) -> Optional[str]:
        """Call Gemini API for LLM summary."""
        try:
            # Use Gemini API instead of OpenAI
            gemini_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent"
            
            headers = {
                "Content-Type": "application/json",
            }
            
            params = {
                "key": self.llm_api_key
            }
            
            payload = {
                "contents": [{
                    "parts": [{
                        "text": prompt
                    }]
                }],
                "generationConfig": {
                    "temperature": 0.7,
                    "topK": 40,
                    "topP": 0.95,
                    "maxOutputTokens": 500,
                }
            }
            
            async with self.rest_session.post(
                gemini_url,
                params=params,
                json=payload,
                headers=headers,
                timeout=30
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    # Extract text from Gemini response
                    if result.get("candidates"):
                        content = result["candidates"][0].get("content", {})
                        parts = content.get("parts", [])
                        if parts:
                            return parts[0].get("text", "")
                else:
                    error_text = await response.text()
                    self.logger.error(f"Gemini API error: {response.status} - {error_text}")
                    
        except Exception as e:
            self.logger.error(f"Error calling Gemini API: {e}")
            
        return None
        
    async def _update_metrics(self, data: Dict[str, Any]) -> None:
        """Update internal metrics from other agents."""
        metric_type = data.get("metric_type")
        metrics = data.get("metrics", {})
        
        if metric_type == "system":
            self.system_metrics.update(metrics)
        elif metric_type == "trading":
            self.trading_metrics.update(metrics)
            
    async def _handle_alert(self, alert_data: Dict[str, Any]) -> None:
        """Handle alert from other agents."""
        severity = AlertSeverity[alert_data.get("severity", "INFO")]
        title = alert_data.get("title", "Alert")
        message = alert_data.get("message", "")
        
        await self._send_alert(severity, title, message)
        
    async def _generate_report(self, request: Dict[str, Any]) -> None:
        """Generate on-demand report."""
        report_type = request.get("type", "summary")
        
        if report_type == "summary":
            summary = await self._generate_basic_summary()
            await self._send_alert(
                AlertSeverity.INFO,
                "On-Demand Report",
                summary,
                use_markdown=True
            )
            
    async def get_monitor_status(self) -> Dict[str, Any]:
        """Get monitoring status."""
        return {
            "agent": self.name,
            "status": "healthy" if self.is_running else "stopped",
            "notifications": {
                "slack_enabled": self.slack_enabled,
                "telegram_enabled": self.telegram_enabled,
                "llm_summaries": self.use_llm_summaries
            },
            "alerts_sent": len(self.alerts_history),
            "last_summary": self.last_summary_time.isoformat(),
            "system_metrics": self.system_metrics,
            "trading_metrics": self.trading_metrics
        }