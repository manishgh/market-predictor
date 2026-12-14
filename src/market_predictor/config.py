from functools import lru_cache
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from market_predictor.app_config import config_get, load_app_config

load_dotenv()


class Settings(BaseSettings):
    alpaca_api_key_id: str | None = Field(default=None, alias="ALPACA_API_KEY_ID")
    alpaca_api_secret_key: SecretStr | None = Field(
        default=None,
        alias="ALPACA_API_SECRET_KEY",
    )
    alpaca_stock_feed: str = Field(default="sip", alias="ALPACA_STOCK_FEED")
    alpaca_trading_base_url: str = Field(default="https://api.alpaca.markets", alias="ALPACA_TRADING_BASE_URL")
    app_config_path: Path = Field(default=Path("configs/default.toml"), alias="APP_CONFIG_PATH")
    sec_user_agent: str = Field(
        default="",
        alias="SEC_USER_AGENT",
    )
    finviz_elite_auth: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("FINVIZ_ELITE_AUTH", "FINVIZ_API_KEY", "finviz_elite_auth"),
    )
    fred_api_key: SecretStr | None = Field(default=None, alias="FRED_API_KEY")
    ibkr_gateway_url: str | None = Field(default=None, alias="IBKR_GATEWAY_URL")
    ibkr_shortstock_ftp_host: str = Field(
        default="ftp3.interactivebrokers.com",
        alias="IBKR_SHORTSTOCK_FTP_HOST",
    )
    finbert_model: str = Field(default="ProsusAI/finbert", alias="FINBERT_MODEL")
    azure_storage_connection_string: SecretStr | None = Field(
        default=None,
        alias="AZURE_STORAGE_CONNECTION_STRING",
    )
    azure_storage_account_url: str | None = Field(default=None, alias="AZURE_STORAGE_ACCOUNT_URL")
    azure_storage_container: str = Field(default="market-data", alias="AZURE_STORAGE_CONTAINER")
    azure_blob_prefix: str = Field(default="market-predictor", alias="AZURE_BLOB_PREFIX")
    runtime_memory_budget_gib: float = Field(default=4.0, alias="RUNTIME_MEMORY_BUDGET_GIB", gt=0)
    runtime_memory_headroom_gib: float = Field(default=0.25, alias="RUNTIME_MEMORY_HEADROOM_GIB", gt=0)
    runtime_max_concurrent_inference: int = Field(
        default=1,
        alias="RUNTIME_MAX_CONCURRENT_INFERENCE",
        ge=1,
    )
    runtime_max_tickers_per_request: int = Field(
        default=100,
        alias="RUNTIME_MAX_TICKERS_PER_REQUEST",
        ge=1,
    )
    runtime_inference_memory_reservation_gib: float = Field(
        default=0.5,
        alias="RUNTIME_INFERENCE_MEMORY_RESERVATION_GIB",
        gt=0,
    )
    runtime_reject_unknown_memory: bool = Field(
        default=False,
        alias="RUNTIME_REJECT_UNKNOWN_MEMORY",
    )
    api_environment: str = Field(default="production", alias="API_ENVIRONMENT")
    api_auth_mode: str = Field(default="entra", alias="API_AUTH_MODE")
    api_jwt_issuer: str | None = Field(default=None, alias="API_JWT_ISSUER")
    api_jwt_audience: str | None = Field(default=None, alias="API_JWT_AUDIENCE")
    api_jwks_path: Path | None = Field(default=None, alias="API_JWKS_PATH")
    api_development_bearer_token: SecretStr | None = Field(
        default=None,
        alias="API_DEVELOPMENT_BEARER_TOKEN",
    )
    api_maximum_body_bytes: int = Field(
        default=65_536,
        alias="API_MAXIMUM_BODY_BYTES",
        ge=1_024,
        le=1_048_576,
    )
    api_maximum_rate_limit_principals: int = Field(
        default=10_000,
        alias="API_MAXIMUM_RATE_LIMIT_PRINCIPALS",
        ge=1,
    )
    api_prediction_requests_per_minute: int = Field(
        default=60,
        alias="API_PREDICTION_REQUESTS_PER_MINUTE",
        ge=1,
    )
    api_operations_requests_per_minute: int = Field(
        default=30,
        alias="API_OPERATIONS_REQUESTS_PER_MINUTE",
        ge=1,
    )
    api_metrics_requests_per_minute: int = Field(
        default=30,
        alias="API_METRICS_REQUESTS_PER_MINUTE",
        ge=1,
    )
    api_replay_requests_per_minute: int = Field(
        default=5,
        alias="API_REPLAY_REQUESTS_PER_MINUTE",
        ge=1,
    )
    api_replay_enabled: bool = Field(default=False, alias="API_REPLAY_ENABLED")
    data_dir: Path = Field(
        default=Path("data"),
        validation_alias=AliasChoices("MARKET_PREDICTOR_DATA_DIR", "DATA_DIR", "data_dir"),
    )

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_api_key_id and self.alpaca_api_secret_value)

    @property
    def has_azure_storage(self) -> bool:
        return bool(self.azure_storage_connection_string_value or self.azure_storage_account_url)

    @property
    def azure_prefix(self) -> str:
        return self.azure_blob_prefix.strip("/")

    @property
    def app_config(self) -> dict[str, Any]:
        return load_app_config(self.app_config_path)

    @property
    def universe_asset_class(self) -> str:
        return str(config_get(self.app_config, "universe.asset_class", "us_equity"))

    @property
    def universe_status(self) -> str:
        return str(config_get(self.app_config, "universe.status", "active"))

    @property
    def universe_exchanges(self) -> set[str]:
        return set(config_get(self.app_config, "universe.exchanges", ["NYSE", "NASDAQ", "AMEX"]))

    @property
    def universe_tradable_only(self) -> bool:
        return bool(config_get(self.app_config, "universe.tradable_only", True))

    @property
    def alpaca_api_secret_value(self) -> str | None:
        return _secret_value(self.alpaca_api_secret_key)

    @property
    def finviz_elite_auth_value(self) -> str | None:
        return _secret_value(self.finviz_elite_auth)

    @property
    def fred_api_key_value(self) -> str | None:
        return _secret_value(self.fred_api_key)

    @property
    def has_finviz_elite(self) -> bool:
        return bool(self.finviz_elite_auth_value)

    @property
    def has_ibkr_gateway(self) -> bool:
        return bool(self.ibkr_gateway_url and self.ibkr_gateway_url.strip())

    @property
    def azure_storage_connection_string_value(self) -> str | None:
        return _secret_value(self.azure_storage_connection_string)

    @property
    def swing_seed_tickers(self) -> list[str]:
        return [str(item).upper() for item in config_get(self.app_config, "swing_universe.seed_tickers", [])]

    @property
    def swing_candidate_tickers(self) -> list[str]:
        values = [str(item).upper() for item in config_get(self.app_config, "swing_universe.candidates", [])]
        return list(dict.fromkeys(values))

    @property
    def market_benchmark_ticker(self) -> str:
        return str(config_get(self.app_config, "market_benchmarks.market", "SPY")).upper()

    @property
    def sector_benchmarks(self) -> dict[str, str]:
        return {str(sector): str(ticker).upper() for sector, ticker in dict(config_get(self.app_config, "sector_benchmarks", {})).items()}

    @property
    def sector_ticker_groups(self) -> dict[str, list[str]]:
        groups = dict(config_get(self.app_config, "sector_tickers", {}))
        return {str(sector): [str(ticker).upper() for ticker in tickers] for sector, tickers in groups.items()}

    @property
    def ticker_sector_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for sector, tickers in self.sector_ticker_groups.items():
            for ticker in tickers:
                mapping.setdefault(ticker.upper(), sector)
        return mapping

    def sector_for_ticker(self, ticker: str) -> str | None:
        return self.ticker_sector_map.get(ticker.upper())

    def sector_benchmark_for_ticker(self, ticker: str) -> str:
        sector = self.sector_for_ticker(ticker)
        if sector and sector in self.sector_benchmarks:
            return self.sector_benchmarks[sector]
        return self.market_benchmark_ticker

    @property
    def max_workers(self) -> int:
        return max(1, int(config_get(self.app_config, "performance.max_workers", 6)))

    @property
    def finbert_batch_size(self) -> int:
        return max(1, int(config_get(self.app_config, "performance.finbert_batch_size", 32)))

    @property
    def torch_num_threads(self) -> int:
        return max(0, int(config_get(self.app_config, "performance.torch_num_threads", 0)))


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _secret_value(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value is not None else None
