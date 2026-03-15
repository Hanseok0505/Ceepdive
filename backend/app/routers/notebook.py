"""Notebook Guide 라우터 - NotebookLM 스타일 학습 자료 생성

엔드포인트:
- POST /api/notebook/guide    → 단일 가이드 생성
- POST /api/notebook/guides   → 다중 가이드 일괄 생성
- GET  /api/notebook/guides   → 저장된 가이드 목록
- GET  /api/notebook/types    → 지원 가이드 타입 목록
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Optional
from ..security import check_rate_limit, sanitize_error_message
from ..services.notebook_guide_service import (
    get_notebook_guide_service, GuideType,
)
from ..services.document_service import get_document_service
from ..services.persistence import get_persistence

router = APIRouter(prefix="/api/notebook", tags=["Notebook Guide"])


class GuideRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=1, max_length=10)
    guide_type: str = Field("briefing_doc", pattern=r"^(faq|study_guide|timeline|briefing_doc|key_concepts|toc|executive_summary|action_items)$")
    custom_instruction: Optional[str] = Field(None, max_length=2000)


class MultiGuideRequest(BaseModel):
    document_ids: list[str] = Field(..., min_length=1, max_length=10)
    guide_types: list[str] = Field(
        default=["executive_summary", "key_concepts", "faq"],
        max_length=8,
    )
    custom_instruction: Optional[str] = Field(None, max_length=2000)


@router.get("/types")
async def list_guide_types():
    """지원하는 가이드 타입 목록"""
    return {
        "types": [
            {"id": "faq", "name": "FAQ", "description": "자주 묻는 질문과 답변", "icon": "❓"},
            {"id": "study_guide", "name": "학습 가이드", "description": "체계적 학습 자료 (목표, 개념, 복습 질문)", "icon": "📚"},
            {"id": "timeline", "name": "타임라인", "description": "시간순 이벤트 정리", "icon": "📅"},
            {"id": "briefing_doc", "name": "브리핑 문서", "description": "경영진/의사결정자용 요약", "icon": "📋"},
            {"id": "key_concepts", "name": "핵심 개념", "description": "주요 용어/개념 사전", "icon": "🔑"},
            {"id": "toc", "name": "목차", "description": "문서 구조 분석 및 목차 생성", "icon": "📑"},
            {"id": "executive_summary", "name": "Executive Summary", "description": "핵심 요약 및 시사점", "icon": "📊"},
            {"id": "action_items", "name": "액션 아이템", "description": "실행 가능한 할일 목록 도출", "icon": "✅"},
        ]
    }


@router.post("/guide")
async def generate_guide(request: Request, req: GuideRequest):
    """단일 가이드 생성"""
    await check_rate_limit(request, "analysis")

    doc_service = get_document_service()
    guide_service = get_notebook_guide_service()

    # 문서 컨텍스트 구성
    doc_contexts = await _build_doc_contexts(doc_service, req.document_ids)
    if not doc_contexts:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    try:
        guide_type = GuideType(req.guide_type)
        result = await guide_service.generate_guide(
            guide_type=guide_type,
            doc_contexts=doc_contexts,
            custom_instruction=req.custom_instruction,
        )

        # 영속성 저장
        try:
            persistence = get_persistence()
            await persistence.save_guide(
                guide_type=result["guide_type"],
                title=result["title"],
                content=result["content"],
                document_ids=req.document_ids,
            )
        except Exception as e:
            # 저장 실패해도 결과는 반환
            pass

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/guides")
async def generate_multiple_guides(request: Request, req: MultiGuideRequest):
    """다중 가이드 일괄 생성"""
    await check_rate_limit(request, "analysis")

    doc_service = get_document_service()
    guide_service = get_notebook_guide_service()

    doc_contexts = await _build_doc_contexts(doc_service, req.document_ids)
    if not doc_contexts:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    try:
        guide_types = []
        for gt_str in req.guide_types:
            try:
                guide_types.append(GuideType(gt_str))
            except ValueError:
                continue

        if not guide_types:
            raise HTTPException(status_code=400, detail="유효한 가이드 타입이 없습니다.")

        results = await guide_service.generate_all_guides(
            doc_contexts=doc_contexts,
            guide_types=guide_types,
        )

        # 영속성 저장
        try:
            persistence = get_persistence()
            for r in results:
                await persistence.save_guide(
                    guide_type=r["guide_type"],
                    title=r["title"],
                    content=r["content"],
                    document_ids=req.document_ids,
                )
        except Exception:
            pass

        return {"guides": results, "total": len(results)}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/guides")
async def list_saved_guides(request: Request, limit: int = 20):
    """저장된 가이드 목록 조회"""
    await check_rate_limit(request, "default")
    limit = max(1, min(limit, 100))

    try:
        persistence = get_persistence()
        return {"guides": await persistence.list_guides(limit=limit)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


async def _build_doc_contexts(doc_service, document_ids: list[str]) -> list[dict]:
    """문서 ID로부터 컨텍스트 구성"""
    contexts = []
    for doc_id in document_ids:
        doc = await doc_service.get_document(doc_id)
        if not doc:
            continue
        # PostgreSQL text_content에서 직접 조회
        text = await doc_service.get_document_text(doc_id)
        if not text:
            content = doc_service.get_document_content(doc_id)
            if content:
                try:
                    text = content.decode("utf-8", errors="replace")
                except Exception:
                    text = f"[바이너리 파일: {doc.filename}]"
            else:
                text = ""
        contexts.append({
            "document_id": doc_id,
            "filename": doc.filename,
            "content": text,
        })
    return contexts
