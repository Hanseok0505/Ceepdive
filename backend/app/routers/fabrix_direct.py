"""FabriX 직접 호출 라우터 - 보안필터, Agent 직접대화, LLM Serving

KISA 적용:
- SR1: 입력 검증 (Field 제약, model_endpoint 화이트리스트)
- SR2: Rate Limiting
- SR4: 에러 메시지 살균
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from ..services.fabrix_client import get_fabrix_client
from ..security import (
    check_rate_limit,
    sanitize_error_message,
    sanitize_filename,
    validate_file_extension,
)

router = APIRouter(prefix="/api/fabrix", tags=["FabriX Direct"])


# ── 보안 필터 ─────────────────────────────

class SecurityFilterRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    content: str = Field(..., min_length=1, max_length=50000)
    user_ip: str = Field("0.0.0.0", max_length=45)
    target_model: str = Field("INTERNAL", max_length=100)
    target_service: str = Field("GENAI", max_length=100)
    model_name: Optional[str] = Field(None, max_length=200)

    @field_validator("user_ip")
    @classmethod
    def validate_ip(cls, v):
        """IP 주소 형식 검증 (SR1)"""
        import re
        ipv4 = re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$")
        if not ipv4.match(v):
            raise ValueError("유효하지 않은 IP 주소 형식입니다.")
        parts = v.split(".")
        if any(int(p) > 255 for p in parts):
            raise ValueError("유효하지 않은 IP 주소입니다.")
        return v

    @field_validator("target_service")
    @classmethod
    def validate_target_service(cls, v):
        allowed = {"GENAI", "INTERNAL", "EXTERNAL"}
        if v.upper() not in allowed:
            raise ValueError(f"허용되지 않은 target_service: {v}")
        return v


@router.post("/security-filter/check")
async def check_security_filter(request: Request, req: SecurityFilterRequest):
    """보안 필터 체크 - 콘텐츠가 필터링 정책에 위반되는지 확인"""
    await check_rate_limit(request, "default")
    fabrix = get_fabrix_client()
    try:
        result = await fabrix.security_filter_check(
            content=req.content,
            user_ip=req.user_ip,
            target_model=req.target_model,
            target_service=req.target_service,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── FabriX Agent 직접 대화 ────────────────

class AgentChatRequest(BaseModel):
    agent_id: str = Field(..., min_length=1, max_length=200)
    contents: list[str] = Field(..., min_length=1, max_length=10)
    filters: Optional[list[dict]] = Field(None, max_length=10)
    additional_information: Optional[dict] = None

    @field_validator("contents")
    @classmethod
    def validate_contents(cls, v):
        for item in v:
            if len(item) > 50000:
                raise ValueError("개별 content는 50000자를 초과할 수 없습니다.")
        return v


@router.get("/agents")
async def list_fabrix_agents(
    request: Request,
    keyword: str = "",
    page: int = 1,
    limit: int = 10,
):
    """FabriX에 등록된 Agent 목록 조회"""
    await check_rate_limit(request, "default")
    # SR1: 입력 범위 검증
    if len(keyword) > 100:
        keyword = keyword[:100]
    page = max(1, min(page, 1000))
    limit = max(1, min(limit, 100))

    fabrix = get_fabrix_client()
    try:
        return await fabrix.get_agents(keyword=keyword, page=page, limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/agents/chat")
async def agent_direct_chat(request: Request, req: AgentChatRequest):
    """FabriX Agent와 직접 대화 - Knowledge/Tools 활용 답변 생성"""
    await check_rate_limit(request, "chat")
    fabrix = get_fabrix_client()
    try:
        result = await fabrix.agent_chat(
            agent_id=req.agent_id,
            contents=req.contents,
            filters=req.filters,
            additional_info=req.additional_information,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/agents/chat-with-file")
async def agent_chat_with_file(
    request: Request,
    agent_id: str,
    contents: str = "이 파일을 분석해주세요.",
    file: UploadFile = File(...),
):
    """FabriX Agent에 파일과 함께 대화 (코드 인터프리터 Agent용)"""
    await check_rate_limit(request, "chat")

    # SR1: 입력 검증
    if len(agent_id) > 200 or not agent_id.strip():
        raise HTTPException(status_code=400, detail="잘못된 agent_id입니다.")
    if len(contents) > 50000:
        raise HTTPException(status_code=400, detail="contents가 너무 깁니다.")

    fabrix = get_fabrix_client()
    if not file.filename:
        raise HTTPException(status_code=400, detail="파일명이 필요합니다.")

    # SR1: 파일명 살균
    safe_filename = sanitize_filename(file.filename)
    try:
        validate_file_extension(safe_filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    file_content = await file.read()

    # SR1: 파일 크기 검증
    from ..config import get_settings
    settings = get_settings()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(file_content) > max_size or len(file_content) == 0:
        raise HTTPException(
            status_code=400,
            detail=f"파일 크기가 잘못되었습니다 (0~{settings.max_upload_size_mb}MB).",
        )

    try:
        result = await fabrix.agent_chat_with_file(
            agent_id=agent_id,
            file_content=file_content,
            filename=safe_filename,
            contents=[contents],
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── LLM Serving 직접 호출 ────────────────

class LLMDirectRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_endpoint: str = Field(..., min_length=1, max_length=500)
    messages: list[dict] = Field(..., min_length=1, max_length=50)
    stream: bool = False
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_completion_tokens: Optional[int] = Field(None, ge=1, le=32768)
    frequency_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)

    @field_validator("model_endpoint")
    @classmethod
    def validate_model_endpoint(cls, v):
        """SR1: model_endpoint 인젝션 방지"""
        import re
        if not re.match(r"^[a-zA-Z0-9\-_./: ]+$", v):
            raise ValueError("model_endpoint에 허용되지 않은 문자가 포함되어 있습니다.")
        return v

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, v):
        """SR1: messages 스키마 검증"""
        for msg in v:
            if "role" not in msg or "content" not in msg:
                raise ValueError("각 메시지에는 'role'과 'content' 필드가 필요합니다.")
            if msg["role"] not in {"system", "user", "assistant"}:
                raise ValueError(f"허용되지 않은 role: {msg['role']}")
            if not isinstance(msg["content"], str) or len(msg["content"]) > 50000:
                raise ValueError("content는 50000자 이하 문자열이어야 합니다.")
        return v


@router.get("/llm/models")
async def list_llm_models(request: Request):
    """LLM Serving에 사용 가능한 모델 목록 조회"""
    await check_rate_limit(request, "default")
    fabrix = get_fabrix_client()
    try:
        return await fabrix.get_llm_models()
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/llm/completions")
async def llm_direct_completion(request: Request, req: LLMDirectRequest):
    """LLM 직접 호출 - 필터링 미적용, OpenAI 호환 형식

    주의: 이 API는 보안 필터링이 적용되지 않습니다.
    필요시 /api/fabrix/security-filter/check를 먼저 호출하세요.
    """
    await check_rate_limit(request, "chat")
    fabrix = get_fabrix_client()
    try:
        result = await fabrix.llm_direct_call(
            model_endpoint=req.model_endpoint,
            messages=req.messages,
            stream=req.stream,
            temperature=req.temperature,
            max_completion_tokens=req.max_completion_tokens,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── 모든 모델 조회 (멀티모달 포함) ────────

@router.get("/all-models")
async def list_all_models(request: Request):
    """대화 모델 + 이미지 모델(I2T, T2I) 전체 목록 조회"""
    await check_rate_limit(request, "default")
    fabrix = get_fabrix_client()
    try:
        return await fabrix.get_all_models()
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
