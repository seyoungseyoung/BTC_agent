"""Settings and configuration management."""
from typing import Optional

try:
    # Pydantic v2 with separate settings package
    from pydantic_settings import BaseSettings
    from pydantic import Field
    PYDANTIC_V2 = True
except ImportError:
    try:
        # Pydantic v1 with integrated BaseSettings
        from pydantic import BaseSettings, Field
        PYDANTIC_V2 = False
    except ImportError:
        # Fallback for missing pydantic
        class BaseSettings:
            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)
                    
        def Field(default=None, **kwargs):
            return default
        PYDANTIC_V2 = False


class BinanceConfig(BaseSettings):
    """Binance API configuration."""
    api_key: str = Field(..., env="BINANCE_API_KEY")
    api_secret: str = Field(..., env="BINANCE_API_SECRET") 
    testnet: bool = Field(True, env="BINANCE_TESTNET")
    
    if PYDANTIC_V2:
        model_config = {
            "env_file": ".env",
            "extra": "ignore",
            "case_sensitive": False
        }
    else:
        class Config:
            env_file = ".env"
            extra = "ignore"
            case_sensitive = False


class RedisConfig(BaseSettings):
    """Redis configuration."""
    host: str = Field("localhost", env="REDIS_HOST")
    port: int = Field(6379, env="REDIS_PORT")
    db: int = Field(0, env="REDIS_DB")
    password: Optional[str] = Field(None, env="REDIS_PASSWORD")
    
    @property
    def url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"
        
    if PYDANTIC_V2:
        model_config = {
            "env_file": ".env",
            "extra": "ignore",
            "case_sensitive": False
        }
    else:
        class Config:
            env_file = ".env"
            extra = "ignore"
            case_sensitive = False


class TradingConfig(BaseSettings):
    """Trading configuration."""
    symbol: str = Field("BTCUSDT", env="TRADING_SYMBOL")
    max_position_size: float = Field(0.1, env="MAX_POSITION_SIZE")  # 10% of portfolio
    max_daily_loss: float = Field(-0.02, env="MAX_DAILY_LOSS")  # 2% daily loss limit
    max_leverage: float = Field(10.0, env="MAX_LEVERAGE")
    min_signal_confidence: float = Field(0.6, env="MIN_SIGNAL_CONFIDENCE")
    
    # Strategy update intervals
    feature_update_interval_ms: int = Field(1000, env="FEATURE_UPDATE_INTERVAL_MS")  # 1s
    meta_bandit_update_interval_ms: int = Field(300000, env="META_BANDIT_UPDATE_MS")  # 5min
    risk_check_interval_ms: int = Field(5000, env="RISK_CHECK_INTERVAL_MS")  # 5s
    
    if PYDANTIC_V2:
        model_config = {
            "env_file": ".env",
            "extra": "ignore",
            "case_sensitive": False
        }
    else:
        class Config:
            env_file = ".env"
            extra = "ignore"
            case_sensitive = False


class MonitoringConfig(BaseSettings):
    """Monitoring and alerting configuration."""
    max_latency_ms: float = Field(300.0, env="MAX_LATENCY_MS")
    slack_webhook_url: Optional[str] = Field(None, env="SLACK_WEBHOOK_URL")
    log_level: str = Field("INFO", env="LOG_LEVEL")
    
    if PYDANTIC_V2:
        model_config = {
            "env_file": ".env",
            "extra": "ignore",
            "case_sensitive": False
        }
    else:
        class Config:
            env_file = ".env"
            extra = "ignore"
            case_sensitive = False


class AppSettings:
    """Main application settings with lazy initialization."""
    
    def __init__(self):
        self._binance = None
        self._redis = None
        self._trading = None
        self._monitoring = None
    
    @property
    def binance(self) -> BinanceConfig:
        if self._binance is None:
            self._binance = BinanceConfig()
        return self._binance
    
    @property  
    def redis(self) -> RedisConfig:
        if self._redis is None:
            self._redis = RedisConfig()
        return self._redis
    
    @property
    def trading(self) -> TradingConfig:
        if self._trading is None:
            self._trading = TradingConfig()
        return self._trading
    
    @property
    def monitoring(self) -> MonitoringConfig:
        if self._monitoring is None:
            self._monitoring = MonitoringConfig()
        return self._monitoring


# Global settings instance (lazy-loaded)
_settings = None

def get_settings() -> AppSettings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = AppSettings()
    return _settings