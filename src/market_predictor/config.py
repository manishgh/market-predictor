from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    alpaca_api_key_id: str | None = Field(default=None, alias="ALPACA_API_KEY_ID")
    alpaca_api_secret_key: SecretStr | None = Field(
        default=None,
        alias="ALPACA_API_SECRET_KEY",
    )
    alpaca_stock_feed: str = Field(default="sip", alias="ALPACA_STOCK_FEED")
    sec_user_agent: str = Field(
        default="",
        alias="SEC_USER_AGENT",
    )
    finviz_elite_auth: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("FINVIZ_ELITE_AUTH", "FINVIZ_API_KEY", "finviz_elite_auth"),
    )
    fred_api_key: SecretStr | None = Field(default=None, alias="FRED_API_KEY")
    runtime_max_tickers_per_request: int = Field(
        default=100,
        alias="RUNTIME_MAX_TICKERS_PER_REQUEST",
        ge=1,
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

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def has_alpaca(self) -> bool:
        return bool(self.alpaca_api_key_id and self.alpaca_api_secret_value)

    @property
    def alpaca_api_secret_value(self) -> str | None:
        return _secret_value(self.alpaca_api_secret_key)

    @property
    def finviz_elite_auth_value(self) -> str | None:
        return _secret_value(self.finviz_elite_auth)

    @property
    def fred_api_key_value(self) -> str | None:
        return _secret_value(self.fred_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()


def _secret_value(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value is not None else None
