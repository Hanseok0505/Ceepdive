"""분석 라우터 - 단일/다중 문서 분석 및 멀티에이전트 오케스트레이션

KISA 적용:
- SR1: 입력 검증 (document_id, depth 패턴)
- SR2: Rate Limiting
- SR4: 에러 메시지 살균
"""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from typing import Optional
from ..models.schemas import (
    AnalysisRequest,
    MultiAgentAnalysisRequest,
    AnalysisResult,
    MultiAgentResult,
    AnalysisMode,
)
from ..services.agent_orchestrator import get_agent_orchestrator
from ..security import check_rate_limit, sanitize_error_message

router = APIRouter(prefix="/api/analysis", tags=["Analysis"])


class SingleAnalysisRequest(BaseModel):
    document_id: str = Field(..., min_length=1, max_length=100)
    query: Optional[str] = Field(None, max_length=10000)
    depth: str = Field("detailed", pattern=r"^(brief|detailed|comprehensive)$")


@router.post("/single", response_model=AnalysisResult)
async def analyze_single_document(request: Request, req: SingleAnalysisRequest):
    """단일 문서 심층 분석"""
    await check_rate_limit(request, "analysis")
    orchestrator = get_agent_orchestrator()
    try:
        return await orchestrator.single_document_analysis(
            document_id=req.document_id,
            query=req.query,
            depth=req.depth,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/multi-agent", response_model=MultiAgentResult)
async def multi_agent_analysis(request: Request, req: MultiAgentAnalysisRequest):
    """멀티에이전트 병렬 분석 - 여러 전문 에이전트가 동시에 문서를 분석하고 결과를 종합"""
    await check_rate_limit(request, "analysis")
    orchestrator = get_agent_orchestrator()
    try:
        return await orchestrator.run_multi_agent_analysis(
            document_ids=req.document_ids,
            query=req.query,
            agents=req.agents,
            synthesis_prompt=req.synthesis_prompt,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/auto", response_model=MultiAgentResult)
async def auto_analysis(request: Request, req: AnalysisRequest):
    """자동 분석 - 분석 모드에 따라 적절한 에이전트를 자동 선택하여 실행"""
    await check_rate_limit(request, "analysis")
    from ..models.schemas import AgentType

    orchestrator = get_agent_orchestrator()

    # 분석 모드에 따라 에이전트 자동 선택
    if req.mode == AnalysisMode.SINGLE_DOC:
        agents = [AgentType.SUMMARIZER, AgentType.ANALYZER]
    elif req.mode == AnalysisMode.MULTI_DOC:
        agents = [AgentType.SUMMARIZER, AgentType.COMPARATOR, AgentType.ANALYZER]
    else:  # RAG_QUERY
        agents = [AgentType.ANALYZER, AgentType.REPORTER]

    query = req.query or "이 문서를 종합적으로 분석해주세요."
    if req.focus_areas:
        query += f"\n\n특히 다음 영역에 집중하세요: {', '.join(req.focus_areas)}"

    try:
        return await orchestrator.run_multi_agent_analysis(
            document_ids=req.document_ids,
            query=query,
            agents=agents,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
