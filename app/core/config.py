from pydantic_settings import BaseSettings,SettingsConfigDict
from functools import lru_cache
from pathlib import Path
from pydantic import SecretStr,Field

BASE_DIR=Path(__file__).resolve().parents[2]
class Settings(BaseSettings):
    TAVILY_API: str=""
    PINECONE_API_KEY: str=""
    GROQ_API: str=""
    OPENAI_API_KEY :SecretStr =Field(default=SecretStr(""))
    GEMINI_API_KEY :SecretStr =Field(default=SecretStr(""))

    app_name: str = "Enterprise IT Support Agentic RAG Copilot"
    app_env: str = "development"
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    pinecone_index_name: str = "fde-it-support-rag"
    pinecone_namespace: str = "company-it-kb"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    OPENAI_MODEL: str = "gpt-4o-mini"
    GEMINI_MODEL: str = "gemini-2.5-flash"
    top_k: int = 4
    max_retries: int = 1
    admin_api_key: str = "change-me"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")
    GCP_PROJECT_ID: str = "enterprise-agentic-rag-2027"

    BIGQUERY_DATASET: str = "agentic_rag"

    BIGQUERY_TABLE: str = "query_audit"

    
    model_config=SettingsConfigDict(
        env_file=str(BASE_DIR/".env"),
        extra="ignore"
    )

@lru_cache
def get_settings() ->Settings:
    return Settings()
