"""멀티에이전트 오케스트레이터 - AI Provider 추상화 적용

FabriX / Claude API / Bedrock API 모두 지원
"""

import asyncio
import time
import logging
from typing import Optional
from ..config import get_settings, AIProvider
from ..models.schemas import (
    AgentType,
    AnalysisResult,
    MultiAgentResult,
)
from .ai_provider import get_ai_provider
from .document_service import get_document_service

logger = logging.getLogger(__name__)


# ── 에이전트별 시스템 프롬프트 정의 ─────────────────────

AGENT_PROMPTS = {
    AgentType.SUMMARIZER: (
        "당신은 문서 요약 전문 AI입니다. "
        "제공된 문서 내용을 핵심 포인트 중심으로 구조화하여 요약하세요. "
        "중요 키워드, 핵심 논점, 결론을 명확히 정리하세요. "
        "한국어로 작성하세요."
    ),
    AgentType.ANALYZER: (
        "당신은 심층 분석 전문 AI입니다. "
        "제공된 문서를 분석하여 다음을 포함한 인사이트를 도출하세요: "
        "1) 주요 트렌드 및 패턴, 2) 강점과 약점, 3) 잠재적 리스크, "
        "4) 개선 제안사항. 데이터 기반으로 논리적으로 분석하세요."
    ),
    AgentType.COMPARATOR: (
        "당신은 비교 분석 전문 AI입니다. "
        "제공된 여러 문서의 내용을 비교하여 공통점, 차이점, "
        "상충되는 정보, 보완 관계를 분석하세요. "
        "표 형태로 비교 결과를 정리하세요."
    ),
    AgentType.REPORTER: (
        "당신은 전문 리포트 작성 AI입니다. "
        "제공된 분석 결과를 바탕으로 경영진에게 보고할 수 있는 "
        "전문적인 보고서를 작성하세요. "
        "서론, 주요 발견사항, 분석, 결론 및 제언으로 구성하세요."
    ),
    AgentType.TRANSLATOR: (
        "당신은 기술 문서 번역 전문 AI입니다. "
        "정확하고 자연스러운 번역을 제공하되, "
        "기술 용어는 원문을 병기하세요."
    ),
}


class AgentOrchestrator:
    """멀티에이전트 오케스트레이션 엔진"""

    def __init__(self):
        self.settings = get_settings()
        self.doc_service = get_document_service()

    @property
    def provider(self):
        return get_ai_provider()

    async def _run_single_agent(
        self,
        agent_type: AgentType,
        query: str,
        document_context: str,
        model_id: Optional[str] = None,
    ) -> AnalysisResult:
        """단일 에이전트 실행 - Provider 자동 전환"""
        start_time = time.time()

        system_prompt = AGENT_PROMPTS.get(agent_type, "")
        full_query = f"[분석 대상 문서]\n{document_context}\n\n[분석 요청]\n{query}"

        try:
            result = await self.provider.chat(
                contents=[full_query],
                system_prompt=system_prompt,
                llm_config={"temperature": 0.3, "max_new_tokens": 4096},
            )

            elapsed = time.time() - start_time
            return AnalysisResult(
                agent_type=agent_type.value,
                content=result.get("content", ""),
                references=result.get("content_references", []),
                processing_time=round(elapsed, 2),
            )
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"에이전트 {agent_type.value} 실행 실패: {e}")
            return AnalysisResult(
                agent_type=agent_type.value,
                content=f"분석 중 오류 발생: {str(e)}",
                processing_time=round(elapsed, 2),
            )

    async def _run_agent_with_fabrix_agent(
        self,
        agent_id: str,
        query: str,
        document_content: Optional[bytes] = None,
        filename: Optional[str] = None,
    ) -> AnalysisResult:
        """FabriX Agent API를 통한 에이전트 실행 (FabriX 전용)"""
        if self.settings.ai_provider != AIProvider.FABRIX:
            return AnalysisResult(
                agent_type="fabrix_agent",
                content="FabriX Agent는 FabriX Provider에서만 사용 가능합니다.",
                processing_time=0,
            )

        from .fabrix_client import get_fabrix_client
        fabrix = get_fabrix_client()
        start_time = time.time()

        try:
            if document_content and filename:
                result = await fabrix.agent_chat_with_file(
                    agent_id=agent_id,
                    file_content=document_content,
                    filename=filename,
                    contents=[query],
                )
            else:
                result = await fabrix.agent_chat(
                    agent_id=agent_id,
                    contents=[query],
                )

            elapsed = time.time() - start_time
            return AnalysisResult(
                agent_type="fabrix_agent",
                content=result.get("content", ""),
                references=result.get("content_references", []),
                processing_time=round(elapsed, 2),
            )
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"FabriX Agent 실행 실패: {e}")
            return AnalysisResult(
                agent_type="fabrix_agent",
                content=f"Agent 실행 오류: {str(e)}",
                processing_time=round(elapsed, 2),
            )

    async def run_multi_agent_analysis(
        self,
        document_ids: list[str],
        query: str,
        agents: list[AgentType],
        synthesis_prompt: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> MultiAgentResult:
        """멀티에이전트 병렬 분석 실행 및 결과 종합"""
        total_start = time.time()

        # 문서 컨텍스트 구성
        document_context = await self._build_document_context(document_ids)

        # 모든 에이전트를 병렬로 실행
        tasks = [
            self._run_single_agent(agent, query, document_context, model_id)
            for agent in agents
        ]
        individual_results = await asyncio.gather(*tasks)

        # 결과 종합 (Synthesis)
        synthesis = await self._synthesize_results(
            individual_results=list(individual_results),
            query=query,
            synthesis_prompt=synthesis_prompt,
            model_id=model_id,
        )

        total_elapsed = time.time() - total_start
        return MultiAgentResult(
            individual_results=list(individual_results),
            synthesis=synthesis,
            total_processing_time=round(total_elapsed, 2),
        )

    async def _build_document_context(self, document_ids: list[str]) -> str:
        """문서 ID들로부터 분석용 컨텍스트 텍스트 구성"""
        contexts = []
        for doc_id in document_ids:
            doc = await self.doc_service.get_document(doc_id)
            if doc:
                # PostgreSQL text_content 우선 조회
                text = await self.doc_service.get_document_text(doc_id)
                if not text:
                    # 폴백: 로컬 파일에서 직접 읽기
                    content = self.doc_service.get_document_content(doc_id)
                    if content:
                        try:
                            text = content.decode("utf-8", errors="replace")
                        except Exception:
                            text = f"[바이너리 파일: {doc.filename}]"
                if text:
                    contexts.append(f"--- {doc.filename} ---\n{text[:8000]}")
        return "\n\n".join(contexts) if contexts else "[문서를 찾을 수 없습니다]"

    async def _synthesize_results(
        self,
        individual_results: list[AnalysisResult],
        query: str,
        synthesis_prompt: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> str:
        """개별 에이전트 결과를 종합하여 최종 보고서 생성"""
        # 각 에이전트 결과를 종합 프롬프트에 포함
        results_text = ""
        for result in individual_results:
            results_text += (
                f"\n### [{result.agent_type}] 분석 결과\n{result.content}\n"
            )

        default_synthesis = (
            "당신은 여러 전문가의 분석 결과를 종합하는 수석 분석가입니다. "
            "각 전문가의 분석 결과를 통합하여 일관성 있는 최종 보고서를 작성하세요. "
            "공통된 발견, 상충되는 의견, 핵심 인사이트를 종합하세요."
        )

        full_query = (
            f"[원래 분석 요청]\n{query}\n\n"
            f"[각 전문가 분석 결과]{results_text}\n\n"
            f"위 분석 결과들을 종합하여 최종 보고서를 작성해주세요."
        )

        try:
            result = await self.provider.chat(
                contents=[full_query],
                system_prompt=synthesis_prompt or default_synthesis,
                llm_config={"temperature": 0.3, "max_new_tokens": 4096},
            )
            return result.get("content", "종합 결과를 생성할 수 없습니다.")
        except Exception as e:
            logger.error(f"결과 종합 실패: {e}")
            return f"종합 분석 중 오류 발생: {str(e)}"

    async def single_document_analysis(
        self,
        document_id: str,
        query: Optional[str] = None,
        depth: str = "detailed",
    ) -> AnalysisResult:
        """단일 문서에 대한 심층 분석"""
        default_query = (
            "이 문서를 심층 분석하세요. 다음 항목을 포함하세요: "
            "1) 핵심 요약, 2) 주요 포인트, 3) 데이터/근거 분석, "
            "4) 시사점 및 제언"
        )
        document_context = await self._build_document_context([document_id])

        return await self._run_single_agent(
            agent_type=AgentType.ANALYZER,
            query=query or default_query,
            document_context=document_context,
        )


# 싱글톤
_orchestrator: Optional[AgentOrchestrator] = None


def get_agent_orchestrator() -> AgentOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AgentOrchestrator()
    return _orchestrator
