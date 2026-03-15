"""Web Search 통합 라우터 - Perplexity 스타일 검색+RAG

엔드포인트:
- POST /api/search/query       → 웹검색+문서 융합 답변 (인용 포함)
- POST /api/search/web         → 단순 웹 검색
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Optional
from ..security import check_rate_limit, sanitize_error_message
from ..services.web_search_service import get_web_search_service
from ..services.citation_service import get_citation_service
from ..services.document_service import get_document_service
from ..services.ai_provider import get_ai_provider
from ..services.followup_service import get_followup_service

router = APIRouter(prefix="/api/search", tags=["Web Search RAG"])


class SearchQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    document_ids: list[str] = Field(default_factory=list, max_length=10)
    focus_mode: str = Field("balanced", pattern=r"^(academic|executive|technical|creative|balanced)$")
    enable_web_search: bool = True
    enable_follow_ups: bool = True
    conversation_history: list[dict] = Field(default_factory=list, max_length=20)


class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    max_results: int = Field(5, ge=1, le=10)


@router.post("/query")
async def search_augmented_query(request: Request, req: SearchQueryRequest):
    """웹검색 + 문서 RAG 통합 질의응답 (인용 포함)

    Perplexity/NotebookLM 스타일:
    - 문서 내용 + 웹 검색 결과를 통합
    - 인라인 인용 번호로 출처 표시
    - 후속 질문 추천
    """
    await check_rate_limit(request, "chat")

    doc_service = get_document_service()
    citation_service = get_citation_service()
    web_search = get_web_search_service()
    provider = get_ai_provider()

    # 1. 문서 컨텍스트 구성
    doc_contexts = []
    for doc_id in req.document_ids:
        doc = await doc_service.get_document(doc_id)
        if not doc:
            continue
        text = await doc_service.get_document_text(doc_id)
        if not text:
            content = doc_service.get_document_content(doc_id)
            if content:
                try:
                    text = content.decode("utf-8", errors="replace")
                except Exception:
                    text = ""
        if text:
            doc_contexts.append({
                "document_id": doc_id,
                "filename": doc.filename,
                "content": text[:12000],
            })

    # 2. 웹 검색 (옵션)
    web_results = []
    if req.enable_web_search:
        try:
            queries = web_search.generate_search_queries(req.query)
            for q in queries[:2]:
                results = await web_search.search(q, max_results=3)
                web_results.extend(results)
            # 중복 제거
            seen_urls = set()
            unique_results = []
            for r in web_results:
                if r.url not in seen_urls:
                    seen_urls.add(r.url)
                    unique_results.append(r)
            web_results = unique_results[:5]
        except Exception as e:
            pass  # 웹검색 실패해도 문서 RAG로 계속

    # 3. 통합 컨텍스트
    all_contexts = doc_contexts
    if web_results:
        all_contexts = web_search.build_search_augmented_context(
            web_results, doc_contexts
        )

    # 4. 인용 기반 프롬프트 생성
    system_prompt, user_prompt = citation_service.build_citation_prompt(
        query=req.query,
        doc_contexts=all_contexts,
        focus_mode=req.focus_mode,
    )

    # 5. AI 호출
    try:
        contents = []
        for msg in req.conversation_history[-6:]:
            contents.append(msg.get("content", ""))
        contents.append(user_prompt)

        result = await provider.chat(
            contents=contents,
            system_prompt=system_prompt,
            llm_config={"temperature": 0.3},
        )
        response_text = result.get("content", "")

    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))

    # 6. 인용 추출 및 검증
    grounded = citation_service.extract_citations(response_text, all_contexts)

    # 7. 후속 질문 생성 (비동기, 선택적)
    follow_ups = []
    if req.enable_follow_ups:
        try:
            followup_service = get_followup_service()
            doc_names = [ctx.get("filename", "") for ctx in doc_contexts]
            follow_ups = await followup_service.generate_follow_ups(
                query=req.query,
                response=response_text[:1000],
                conversation_history=req.conversation_history,
                document_names=doc_names,
            )
        except Exception:
            pass

    # 8. 사용량 추적
    try:
        from ..services.persistence import get_persistence
        persistence = get_persistence()
        await persistence.track_usage(
            provider=provider.provider_name,
            endpoint="search/query",
            input_tokens=len(user_prompt) // 4,  # 근사치
            output_tokens=len(response_text) // 4,
        )
    except Exception:
        pass

    return {
        "content": grounded.content,
        "citations": [c.to_dict() for c in grounded.citations],
        "grounding_score": grounded.grounding_score,
        "ungrounded_claims": grounded.ungrounded_claims,
        "web_sources": [r.to_dict() for r in web_results],
        "follow_up_questions": follow_ups,
        "focus_mode": req.focus_mode,
        "source_count": len(all_contexts),
    }


@router.post("/web")
async def web_search(request: Request, req: WebSearchRequest):
    """단순 웹 검색"""
    await check_rate_limit(request, "chat")

    search_service = get_web_search_service()
    try:
        results = await search_service.search(req.query, max_results=req.max_results)
        return {
            "query": req.query,
            "results": [r.to_dict() for r in results],
            "total": len(results),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
