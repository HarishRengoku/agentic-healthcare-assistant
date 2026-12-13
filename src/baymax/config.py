"""Centralized configuration for BAYMAX v2.0 using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREFERRED_LOCAL_CHAT_MODELS = [
    "hf.co/unsloth/medgemma-4b-it-GGUF",
    "williamljx/medgemma-4b-it",
    "medgemma:4b",
    "medgemma1.5:4b",
    "medgemma2",
    "qwen2.5:7b",
    "llama3.1:8b",
    "qwen2.5:3b",
    "llama3.2",
]

PREFERRED_TOOL_LOCAL_MODELS = [
    "qwen2.5:7b",
    "medgemma2",
    "llama3.1:8b",
    "llama3.2:3b",
    "llama3.2",
]

PREFERRED_FAST_LOCAL_MODELS = [
    "llama3.2:3b",
    "llama3.2",
    "qwen2.5:3b",
    "gemma3:4b",
]

PREFERRED_LOCAL_VISION_MODELS = [
    "qwen2.5vl:7b",
    "llama3.2-vision",
    "llava",
    "minicpm-v",
]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_prefix="BAYMAX_",
        extra="ignore",
    )

    # Paths (always anchored to PROJECT_ROOT regardless of CWD)
    project_root: Path = Field(default=PROJECT_ROOT)
    chroma_db_dir: Path = Field(default=PROJECT_ROOT / "medical_langchain_db")
    workspace_dir: Path = Field(default=PROJECT_ROOT / "workspace")
    eval_reports_dir: Path = Field(default=PROJECT_ROOT / "eval_reports")

    # ChromaDB collection
    chroma_collection_name: str = "medical_textbooks"

    # LLM configuration
    llm_provider: Literal["ollama", "openai", "gemini"] = "ollama"
    llm_model: str = "auto"
    tool_llm_model: str = "auto"
    fast_llm_model: str = "auto"
    embed_model: str = "mxbai-embed-large"
    vision_model: str = "auto"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.2

    # Optional cloud API keys (read unprefixed too via alias or os.environ)
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    google_api_key: str | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    ncbi_api_key: str | None = Field(default=None, validation_alias="NCBI_API_KEY")

    # Consultation & agent limits
    max_follow_up_questions: int = 4
    min_follow_up_questions: int = 2
    max_critic_revisions: int = 1
    max_react_hops: int = 3
    rag_top_k: int = 8
    default_patient_id: str = "default_patient"
    http_timeout_seconds: float = 12.0

    @property
    def chroma_sqlite_path(self) -> Path:
        return self.chroma_db_dir / "chroma.sqlite3"

    @property
    def soul_path(self) -> Path:
        return self.workspace_dir / "SOUL.md"

    @property
    def patients_dir(self) -> Path:
        return self.workspace_dir / "patients"

    @property
    def case_db_path(self) -> Path:
        return self.workspace_dir / "baymax_cases.sqlite3"

    @property
    def heartbeat_db_path(self) -> Path:
        return self.workspace_dir / "heartbeats.sqlite3"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    settings = Settings()
    settings.workspace_dir.mkdir(parents=True, exist_ok=True)
    settings.patients_dir.mkdir(parents=True, exist_ok=True)
    return settings

