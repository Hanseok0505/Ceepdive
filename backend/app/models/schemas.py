"""DeepDive 데이터 모델 정의

KISA SR1 적용: 모든 입력 필드에 길이 제한 및 범위 검증
"""

from pydantic import BaseModel, Field, field_validator
from typing import Optional
from enum import Enum
from datetime import datetime


# ── Enums ──────────────────────────────────────────────

class AnalysisMode(str, Enum):
    SINGLE_DOC = "single_doc"
    MULTI_DOC = "multi_doc"
    RAG_QUERY = "rag_query"

class ReportFormat(str, Enum):
    TEXT = "text"
    HTML = "html"
    PPTX = "pptx"
    MARKDOWN = "markdown"

class SummaryStyle(str, Enum):
    PARAGRAPH_BASIC = "paragraph-basic"
    PARAGRAPH_DETAIL = "paragraph-in-detail"
    PARAGRAPH_SHORT = "paragraph-within-3lines"
    BULLET_BASIC = "bullet-form-basic"
    BULLET_DETAIL = "bullet-in-detail"
    BULLET_SHORT = "bullet-within-3lines"

class AgentType(str, Enum):
    SUMMARIZER = "summarizer"
    ANALYZER = "analyzer"
    COMPARATOR = "comparator"
    REPORTER = "reporter"
    TRANSLATOR = "translator"

class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    EMBEDDING = "embedding"
    READY = "ready"
    ERROR = "error"


# ── Request Models (SR1: 입력 검증 강화) ──────────────

class ChatRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    message: str = Field(..., min_length=1, max_length=50000)
    model_id: Optional[str] = Field(None, max_length=200)
    system_prompt: Optional[str] = Field(None, max_length=10000)
    is_stream: bool = False
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    max_new_tokens: Optional[int] = Field(None, ge=1, le=32768)
    conversation_history: list[dict] = Field(default_factory=list, max_length=50)


class RAGChatRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    message: str = Field(..., min_length=1, max_length=50000)
    model_id: Optional[str] = Field(None, max_length=200)
    knowledge_asset_id: Optional[str] = Field(None, max_length=200)
    embed_file_uuid: Optional[str] = Field(None, max_length=200)
    system_prompt: Optional[str] = Field(None, max_length=10000)
    is_stream: bool = False


class AnalysisRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=1, max_length=20)
    mode: AnalysisMode = AnalysisMode.SINGLE_DOC
    query: Optional[str] = Field(None, max_length=10000)
    analysis_depth: str = Field("detailed", pattern=r"^(brief|detailed|comprehensive)$")
    focus_areas: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, v):
        for doc_id in v:
            if len(doc_id) > 100 or not doc_id.strip():
                raise ValueError("잘못된 문서 ID입니다.")
        return v


class MultiAgentAnalysisRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=1, max_length=20)
    query: str = Field(..., min_length=1, max_length=10000)
    agents: list[AgentType] = Field(
        default_factory=lambda: [
            AgentType.SUMMARIZER,
            AgentType.ANALYZER,
            AgentType.REPORTER,
        ],
        max_length=5,
    )
    synthesis_prompt: Optional[str] = Field(None, max_length=10000)


class ReportRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    analysis_results: dict
    format: ReportFormat = ReportFormat.HTML
    template: Optional[str] = Field(None, max_length=200)
    include_sources: bool = True
    language: str = Field("ko", pattern=r"^[a-z]{2}$")


class TranslationRequest(BaseModel):
    style: str = Field("basic", pattern=r"^(basic|politly|friendly)$")


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10000)
    asset_id: Optional[str] = Field(None, max_length=200)
    filters: list[dict] = Field(default_factory=list, max_length=10)


class SecurityFilterRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    content: str = Field(..., min_length=1, max_length=50000)
    user_ip: Optional[str] = Field(None, max_length=45)  # IPv6 max
    target_model: str = Field("INTERNAL", max_length=100)

    @field_validator("user_ip")
    @classmethod
    def validate_ip(cls, v):
        """IP 주소 형식 검증 (SR1)"""
        if v is None:
            return v
        import re
        ipv4 = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
        if not ipv4.match(v):
            raise ValueError("유효하지 않은 IP 주소 형식입니다.")
        parts = v.split(".")
        if any(int(p) > 255 for p in parts):
            raise ValueError("유효하지 않은 IP 주소입니다.")
        return v


# ── Response Models ────────────────────────────────────

class DocumentInfo(BaseModel):
    id: str
    filename: str
    file_size: int
    status: DocumentStatus
    file_uuid: Optional[str] = None
    embed_file_uuid: Optional[str] = None
    uploaded_at: datetime = Field(default_factory=datetime.now)


class ChatResponse(BaseModel):
    model_config = {"protected_namespaces": ()}
    content: str
    model_type: Optional[str] = None
    finish_reason: Optional[str] = None
    reasoning_content: Optional[str] = None
    references: list = Field(default_factory=list)
    response_code: Optional[str] = None


class AnalysisResult(BaseModel):
    agent_type: str
    content: str
    references: list = Field(default_factory=list)
    processing_time: float = 0.0


class MultiAgentResult(BaseModel):
    individual_results: list[AnalysisResult]
    synthesis: str
    total_processing_time: float


class ReportResponse(BaseModel):
    title: str
    format: ReportFormat
    content: Optional[str] = None
    # SR4: 내부 파일 경로 대신 다운로드 URL만 노출
    download_url: Optional[str] = None
    generated_at: datetime = Field(default_factory=datetime.now)


class KnowledgeSearchResult(BaseModel):
    id: str
    content: str
    title: Optional[str] = None
    filename: Optional[str] = None
    url: Optional[str] = None
    rank_score: float = 0.0


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.1.0"
    ai_connected: bool = False
    provider: str = ""
    available_models: list[str] = Field(default_factory=list)
