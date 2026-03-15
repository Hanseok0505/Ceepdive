"""DeepDive 서비스 설정

Infrastructure:
- PostgreSQL: 문서/대화/사용량 영속 저장
- Elasticsearch: 풀텍스트 검색
- Milvus: 벡터 임베딩 + 시맨틱 검색
- AI Provider: FabriX / Claude / Bedrock
"""

from pydantic_settings import BaseSettings
from functools import lru_cache
from enum import Enum


class AIProvider(str, Enum):
    FABRIX = "fabrix"
    CLAUDE = "claude"
    BEDROCK = "bedrock"


class Settings(BaseSettings):
    # ── AI Provider ──
    ai_provider: AIProvider = AIProvider.CLAUDE

    # ── FabriX API ──
    fabrix_base_url: str = "https://fabrix.samsung.com"
    fabrix_client_token: str = ""
    fabrix_openapi_token: str = ""
    fabrix_user_email: str = ""

    # ── Claude API ──
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-4-20250514"
    claude_max_tokens: int = 4096

    # ── AWS Bedrock ──
    aws_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    bedrock_model_id: str = "anthropic.claude-sonnet-4-20250514-v1:0"
    bedrock_max_tokens: int = 4096

    # ── PostgreSQL ──
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "deepdive"
    postgres_password: str = "deepdive"
    postgres_db: str = "deepdive"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_sync_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ── Elasticsearch ──
    elasticsearch_url: str = "http://localhost:9200"
    elasticsearch_index: str = "deepdive_documents"
    elasticsearch_user: str = ""
    elasticsearch_password: str = ""

    # ── Milvus ──
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection: str = "deepdive_embeddings"
    embedding_dim: int = 1024  # Claude/Cohere embedding dimension

    # ── Default FabriX Model IDs ──
    default_chat_model_id: str = ""
    default_rag_model_id: str = ""
    default_agent_id: str = ""
    default_knowledge_asset_id: str = ""

    # ── Server ──
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    # ── Upload ──
    max_upload_size_mb: int = 50
    upload_dir: str = "./uploads"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "protected_namespaces": (),
    }

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]

    @property
    def fabrix_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-fabrix-client": self.fabrix_client_token,
            "x-openapi-token": self.fabrix_openapi_token,
        }
        if self.fabrix_user_email:
            headers["x-generative-ai-user-email"] = self.fabrix_user_email
        return headers

    @property
    def fabrix_multipart_headers(self) -> dict[str, str]:
        headers = {
            "x-fabrix-client": self.fabrix_client_token,
            "x-openapi-token": self.fabrix_openapi_token,
        }
        if self.fabrix_user_email:
            headers["x-generative-ai-user-email"] = self.fabrix_user_email
        return headers


@lru_cache
def get_settings() -> Settings:
    return Settings()
