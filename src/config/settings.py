"""
Central configuration for the AI Research Platform.

All settings are loaded from environment variables with sensible defaults.
Uses pydantic-settings for validation and type coercion.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMSettings(BaseSettings):
    """LLM provider configuration."""

    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    primary_model: str = "gpt-4o"
    fast_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"


class DataSourceSettings(BaseSettings):
    """API keys and configuration for data sources."""

    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    newsapi_key: str = ""
    sec_edgar_email: str = "ai-research-bot@example.com"


class PipelineSettings(BaseSettings):
    """Pipeline execution configuration."""

    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # Minimum sources required before proceeding to validation
    min_sources_per_vertical: int = 5
    # Maximum sources to collect per vertical
    max_sources_per_vertical: int = 30
    # Source recency window (days)
    source_max_age_days: int = 180
    # Credibility score threshold (0.0 - 1.0)
    credibility_threshold: float = 0.75
    # Deduplication cosine similarity threshold
    dedup_similarity_threshold: float = 0.92
    # Fact-check: minimum independent sources for a claim
    min_corroborating_sources: int = 2
    # Web fetching rate limit (seconds between requests to same domain)
    rate_limit_seconds: float = 2.0


class Settings(BaseSettings):
    """Root settings combining all sub-configurations."""

    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # Paths
    project_root: Path = Path(__file__).parent.parent.parent
    output_dir: Path = Path("./output")
    chroma_persist_dir: Path = Path("./data/chromadb")
    source_registries_dir: Path = Path(__file__).parent / "source_registries"

    # Logging
    log_level: str = "INFO"
    langsmith_api_key: str = ""
    langsmith_project: str = "ai-research-platform"

    # Supported verticals
    verticals: list[str] = ["finance", "defense", "pharma"]

    # Sub-settings
    llm: LLMSettings = LLMSettings()
    data_sources: DataSourceSettings = DataSourceSettings()
    pipeline: PipelineSettings = PipelineSettings()


# Singleton instance
settings = Settings()
