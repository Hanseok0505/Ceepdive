"""사용량 대시보드 라우터

빅테크 AI 플랫폼 벤치마킹:
- 토큰 사용량 추적
- 프로바이더별 통계
- 일별 추이
- 비용 추정
"""

from fastapi import APIRouter, HTTPException, Request
from ..security import check_rate_limit, sanitize_error_message
from ..services.persistence import get_persistence

router = APIRouter(prefix="/api/usage", tags=["Usage & Analytics"])


@router.get("/summary")
async def usage_summary(request: Request, days: int = 30):
    """사용량 요약 대시보드"""
    await check_rate_limit(request, "default")
    days = max(1, min(days, 365))

    try:
        persistence = get_persistence()
        return await persistence.get_usage_summary(days=days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/conversations")
async def conversation_list(request: Request, limit: int = 50, offset: int = 0):
    """저장된 대화 목록"""
    await check_rate_limit(request, "default")
    limit = max(1, min(limit, 100))
    offset = max(0, offset)

    try:
        persistence = get_persistence()
        conversations = await persistence.list_conversations(limit=limit, offset=offset)
        return {"conversations": conversations, "total": len(conversations)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/conversations/{conv_id}/messages")
async def conversation_messages(request: Request, conv_id: str):
    """대화 메시지 기록 조회"""
    await check_rate_limit(request, "default")

    import re
    if not re.match(r"^[a-f0-9\-]{36}$", conv_id):
        raise HTTPException(status_code=400, detail="잘못된 대화 ID입니다.")

    try:
        persistence = get_persistence()
        conv = await persistence.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="대화를 찾을 수 없습니다.")
        messages = await persistence.get_messages(conv_id)
        return {"conversation": conv, "messages": messages}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
