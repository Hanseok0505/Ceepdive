"""채팅 라우터 - 일반 채팅, RAG 질의응답, SSE 스트리밍, 대화 세션 관리

KISA 적용:
- SR1: 입력 검증 (세션 ID, 메시지 길이)
- SR2: Rate Limiting, 세션 TTL
- SR4: 에러 메시지 살균
"""

import uuid
import json
import logging
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from ..models.schemas import (
    ChatRequest,
    RAGChatRequest,
    ChatResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResult,
)
from ..services.rag_service import get_rag_service
from ..services.ai_provider import get_ai_provider
from ..config import get_settings, AIProvider
from ..security import (
    check_rate_limit,
    sanitize_error_message,
    SESSION_TTL_SECONDS,
    MAX_SESSIONS_PER_IP,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])

# ── 인메모리 세션 저장소 ─────────────────
_sessions: dict[str, dict] = {}

# 세션 ID 형식 검증용 (UUID v4)
import re
_SESSION_ID_RE = re.compile(r"^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$")


def _validate_session_id(session_id: str) -> None:
    """세션 ID 형식 검증 (SR1)"""
    if not _SESSION_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="잘못된 세션 ID 형식입니다.")


def _cleanup_expired_sessions() -> None:
    """만료된 세션 정리 (SR2: 세션 TTL)"""
    now = datetime.now()
    expired = []
    for sid, data in _sessions.items():
        created = datetime.fromisoformat(data["created_at"])
        last_active = datetime.fromisoformat(data.get("last_active", data["created_at"]))
        if (now - last_active).total_seconds() > SESSION_TTL_SECONDS:
            expired.append(sid)
    for sid in expired:
        del _sessions[sid]
    if expired:
        logger.info(f"만료된 세션 {len(expired)}개 정리됨")


class SessionMessage(BaseModel):
    role: str
    content: str
    timestamp: str = ""
    references: list = Field(default_factory=list)


class SessionInfo(BaseModel):
    session_id: str
    created_at: str
    message_count: int
    last_message: Optional[str] = None


class RagDocumentChatRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    message: str = Field(..., min_length=1, max_length=50000)
    document_ids: list[str] = Field(..., min_length=1, max_length=20)
    model_id: Optional[str] = Field(None, max_length=200)
    system_prompt: Optional[str] = Field(None, max_length=10000)


# ── 일반 채팅 ─────────────────────────────

@router.post("/", response_model=ChatResponse)
async def chat(request: Request, req: ChatRequest):
    """일반 채팅 - AI Provider 자동 전환"""
    await check_rate_limit(request, "chat")
    service = get_rag_service()
    try:
        llm_config = {}
        if req.temperature is not None:
            llm_config["temperature"] = req.temperature
        if req.max_new_tokens is not None:
            llm_config["max_new_tokens"] = req.max_new_tokens

        return await service.chat(
            message=req.message,
            model_id=req.model_id,
            system_prompt=req.system_prompt,
            conversation_history=req.conversation_history,
            llm_config=llm_config if llm_config else None,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── RAG 채팅 ──────────────────────────────

@router.post("/rag", response_model=ChatResponse)
async def rag_chat(request: Request, req: RAGChatRequest):
    """RAG 기반 질의응답 - Knowledge 또는 임베딩 파일 활용"""
    await check_rate_limit(request, "chat")
    service = get_rag_service()
    try:
        return await service.rag_query(
            query=req.message,
            knowledge_asset_id=req.knowledge_asset_id,
            embed_file_uuid=req.embed_file_uuid,
            model_id=req.model_id,
            system_prompt=req.system_prompt,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/rag/document", response_model=ChatResponse)
async def rag_chat_with_document(request: Request, req: RagDocumentChatRequest):
    """특정 문서에 대한 RAG 질의응답"""
    await check_rate_limit(request, "chat")
    service = get_rag_service()
    try:
        return await service.rag_query(
            query=req.message,
            document_ids=req.document_ids,
            model_id=req.model_id,
            system_prompt=req.system_prompt,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── SSE 스트리밍 채팅 ─────────────────────

@router.post("/stream")
async def chat_stream(request: Request, req: ChatRequest):
    """SSE 스트리밍 채팅 - AI Provider 자동 전환"""
    await check_rate_limit(request, "chat")
    provider = get_ai_provider()

    contents = []
    for msg in req.conversation_history:
        contents.append(msg.get("content", ""))
    contents.append(req.message)

    llm_config = {}
    if req.temperature is not None:
        llm_config["temperature"] = req.temperature
    if req.max_new_tokens is not None:
        llm_config["max_new_tokens"] = req.max_new_tokens

    async def event_generator():
        try:
            async for chunk in provider.chat_stream(
                contents=contents,
                system_prompt=req.system_prompt,
                llm_config=llm_config if llm_config else None,
            ):
                yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': sanitize_error_message(str(e))})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── Knowledge 검색 ────────────────────────

@router.post("/knowledge/search", response_model=list[KnowledgeSearchResult])
async def knowledge_search(request: Request, req: KnowledgeSearchRequest):
    """Knowledge 기반 문서 검색"""
    await check_rate_limit(request, "chat")
    service = get_rag_service()
    try:
        return await service.knowledge_search(
            query=req.query,
            asset_id=req.asset_id,
            filters=req.filters,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


# ── 대화 세션 관리 ────────────────────────

@router.post("/sessions/create")
async def create_session(request: Request):
    """새 대화 세션 생성"""
    await check_rate_limit(request, "chat")

    # 만료 세션 정리
    _cleanup_expired_sessions()

    # SR2: IP당 세션 수 제한
    from ..security import rate_limiter
    client_ip = rate_limiter.get_client_ip(request)
    ip_sessions = sum(
        1 for s in _sessions.values() if s.get("client_ip") == client_ip
    )
    if ip_sessions >= MAX_SESSIONS_PER_IP:
        raise HTTPException(
            status_code=429,
            detail=f"세션 수가 최대 {MAX_SESSIONS_PER_IP}개를 초과했습니다.",
        )

    session_id = str(uuid.uuid4())
    now = datetime.now().isoformat()
    _sessions[session_id] = {
        "created_at": now,
        "last_active": now,
        "client_ip": client_ip,
        "messages": [],
    }
    return {"session_id": session_id}


@router.get("/sessions", response_model=list[SessionInfo])
async def list_sessions():
    """활성 대화 세션 목록 조회"""
    _cleanup_expired_sessions()
    result = []
    for sid, data in _sessions.items():
        msgs = data.get("messages", [])
        result.append(
            SessionInfo(
                session_id=sid,
                created_at=data["created_at"],
                message_count=len(msgs),
                last_message=msgs[-1]["content"][:100] if msgs else None,
            )
        )
    return result


@router.post("/sessions/{session_id}/message", response_model=ChatResponse)
async def session_chat(request: Request, session_id: str, req: ChatRequest):
    """세션 기반 채팅 - 대화 기록이 자동으로 유지됨"""
    await check_rate_limit(request, "chat")
    _validate_session_id(session_id)

    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")

    session = _sessions[session_id]

    # SR2: 세션 TTL 체크
    last_active = datetime.fromisoformat(session.get("last_active", session["created_at"]))
    if (datetime.now() - last_active).total_seconds() > SESSION_TTL_SECONDS:
        del _sessions[session_id]
        raise HTTPException(status_code=410, detail="세션이 만료되었습니다.")

    # SR1: 대화 기록 수 제한
    from ..security import MAX_CONVERSATION_HISTORY
    if len(session["messages"]) >= MAX_CONVERSATION_HISTORY * 2:
        raise HTTPException(
            status_code=400,
            detail=f"대화 기록이 최대 {MAX_CONVERSATION_HISTORY}턴을 초과했습니다.",
        )

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in session["messages"]
    ]

    service = get_rag_service()
    try:
        llm_config = {}
        if req.temperature is not None:
            llm_config["temperature"] = req.temperature

        result = await service.chat(
            message=req.message,
            model_id=req.model_id,
            system_prompt=req.system_prompt,
            conversation_history=history,
            llm_config=llm_config if llm_config else None,
        )

        now = datetime.now().isoformat()
        session["last_active"] = now
        session["messages"].append(
            {"role": "user", "content": req.message, "timestamp": now}
        )
        session["messages"].append(
            {"role": "assistant", "content": result.content, "timestamp": now}
        )

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    """세션의 전체 대화 기록 조회"""
    _validate_session_id(session_id)
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    return _sessions[session_id]["messages"]


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """대화 세션 삭제"""
    _validate_session_id(session_id)
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")
    del _sessions[session_id]
    return {"message": "세션이 삭제되었습니다."}
