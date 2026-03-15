"""Notebook Guide 서비스 - 문서 기반 학습 자료 자동 생성

NotebookLM 벤치마킹:
- FAQ 자동 생성
- Study Guide (학습 가이드)
- Timeline (시간순 정리)
- Briefing Doc (브리핑 문서)
- Table of Contents (목차)
- Key Concepts (핵심 개념)
"""

import logging
from typing import Optional
from enum import Enum
from ..config import get_settings
from .ai_provider import get_ai_provider

logger = logging.getLogger(__name__)


class GuideType(str, Enum):
    FAQ = "faq"
    STUDY_GUIDE = "study_guide"
    TIMELINE = "timeline"
    BRIEFING_DOC = "briefing_doc"
    KEY_CONCEPTS = "key_concepts"
    TABLE_OF_CONTENTS = "toc"
    EXECUTIVE_SUMMARY = "executive_summary"
    ACTION_ITEMS = "action_items"


GUIDE_PROMPTS = {
    GuideType.FAQ: """다음 문서 내용을 분석하고 FAQ (자주 묻는 질문) 목록을 생성하세요.

규칙:
- 8~12개의 Q&A 쌍을 생성
- 문서의 핵심 내용을 커버하는 질문
- 답변은 문서 내용에 근거하여 간결하게 (2~4문장)
- 쉬운 질문부터 심화 질문까지 난이도 순으로 배치
- 마지막 1~2개는 비판적/심층적 질문

형식:
**Q1: [질문]**
A: [답변]

**Q2: [질문]**
A: [답변]
...""",

    GuideType.STUDY_GUIDE: """다음 문서 내용을 기반으로 체계적인 학습 가이드를 생성하세요.

구성:
1. **학습 목표** (3~5개) - 이 문서를 통해 알아야 할 것
2. **핵심 개념 정리** - 주요 용어와 개념 설명
3. **핵심 내용 요약** - 섹션별 중요 포인트
4. **연결 관계도** - 개념 간 관계 설명
5. **복습 질문** (5개) - 이해도 확인용 질문
6. **심화 학습 포인트** - 더 깊이 살펴볼 주제

학습자가 문서의 내용을 체계적으로 이해하고 기억할 수 있도록 구성하세요.""",

    GuideType.TIMELINE: """다음 문서 내용에서 시간순 이벤트/과정을 추출하여 타임라인을 생성하세요.

규칙:
- 시간/순서가 있는 모든 이벤트를 추출
- 명시적 날짜가 없으면 논리적 순서로 배치
- 각 이벤트에 간단한 설명 포함 (1~2문장)
- 이벤트 간 인과관계 표시

형식:
📅 **[시점/단계 1]** - [이벤트 제목]
   [간단한 설명. 이전 단계와의 연결.]

📅 **[시점/단계 2]** - [이벤트 제목]
   [간단한 설명.]
...""",

    GuideType.BRIEFING_DOC: """다음 문서 내용을 기반으로 경영진/의사결정자를 위한 브리핑 문서를 생성하세요.

구성:
1. **한줄 요약** (Executive One-Liner)
2. **배경** - 왜 이 주제가 중요한지 (3문장)
3. **핵심 발견사항** (3~5개 bullet)
4. **시사점** - 비즈니스/조직에 미치는 영향
5. **리스크 요인** - 주의해야 할 점
6. **권고 사항** - 실행 가능한 다음 단계 (3개)
7. **데이터 포인트** - 핵심 수치/통계 (있는 경우)

간결하고 액션 지향적으로 작성하세요. 총 A4 1페이지 분량으로.""",

    GuideType.KEY_CONCEPTS: """다음 문서에서 핵심 개념/키워드를 추출하고 설명하세요.

규칙:
- 10~15개의 핵심 개념을 추출
- 각 개념에 대해:
  - 정의 (1~2문장)
  - 문서에서의 맥락 (어떤 의미로 사용되었는지)
  - 관련 개념과의 연결
- 중요도 순으로 정렬
- 개념 간 관계를 마지막에 요약

형식:
### 1. [개념명]
**정의:** [설명]
**문서 맥락:** [이 문서에서 어떻게 다뤄지는지]
**관련 개념:** [다른 핵심 개념과의 연결]
...""",

    GuideType.TABLE_OF_CONTENTS: """다음 문서의 구조를 분석하여 상세한 목차를 생성하세요.

규칙:
- 문서의 논리적 구조를 반영한 계층적 목차
- 각 항목에 해당 섹션의 1줄 요약 포함
- 2~3단계 깊이로 구성
- 문서에 명시적 섹션이 없어도 내용 기반으로 논리적 구조 파악

형식:
1. **[대주제]** — [1줄 요약]
   1.1 [소주제] — [요약]
   1.2 [소주제] — [요약]
2. **[대주제]** — [1줄 요약]
   2.1 [소주제] — [요약]
...""",

    GuideType.EXECUTIVE_SUMMARY: """다음 문서의 핵심을 담은 Executive Summary를 작성하세요.

구성:
- **제목**: 문서의 핵심을 담은 한 문장
- **요약** (3~5 문장): 전체 내용의 핵심
- **주요 발견사항** (3~5개): 가장 중요한 포인트
- **결론/시사점** (2~3문장): So What? → Now What?
- **핵심 수치** (있는 경우): 주요 데이터 포인트

A4 반 페이지 분량, 비전문가도 이해할 수 있는 수준으로.""",

    GuideType.ACTION_ITEMS: """다음 문서를 분석하여 실행 가능한 액션 아이템을 도출하세요.

규칙:
- 즉시 실행 가능한 구체적 항목으로 작성
- 우선순위별로 분류 (높음/중간/낮음)
- 각 항목에 예상 소요시간/리소스 명시
- 담당자/팀 역할 제안 (일반적)

형식:
🔴 **우선순위 높음**
- [ ] [액션 아이템] — [예상 소요] | [담당 역할]
- [ ] [액션 아이템] — [예상 소요] | [담당 역할]

🟡 **우선순위 중간**
- [ ] [액션 아이템] — [예상 소요] | [담당 역할]

🟢 **우선순위 낮음**
- [ ] [액션 아이템] — [예상 소요] | [담당 역할]
""",
}


class NotebookGuideService:
    """문서 기반 학습/분석 자료 자동 생성"""

    MAX_DOC_CHARS = 15000  # 문서당 최대 입력 길이

    async def generate_guide(
        self,
        guide_type: GuideType,
        doc_contexts: list[dict],
        custom_instruction: Optional[str] = None,
    ) -> dict:
        """가이드 자료 생성

        Args:
            guide_type: 생성할 가이드 타입
            doc_contexts: [{"filename": ..., "content": ...}]
            custom_instruction: 사용자 추가 지시 (선택)

        Returns:
            {"guide_type": ..., "title": ..., "content": ..., "document_names": [...]}
        """
        provider = get_ai_provider()

        # 시스템 프롬프트
        system_prompt = GUIDE_PROMPTS.get(guide_type, GUIDE_PROMPTS[GuideType.BRIEFING_DOC])

        if custom_instruction:
            system_prompt += f"\n\n추가 지시: {custom_instruction}"

        # 문서 컨텍스트 구성
        doc_parts = []
        doc_names = []
        for ctx in doc_contexts:
            name = ctx.get("filename", "문서")
            content = ctx.get("content", "")[:self.MAX_DOC_CHARS]
            doc_parts.append(f"=== {name} ===\n{content}")
            doc_names.append(name)

        user_prompt = "\n\n".join(doc_parts)

        try:
            result = await provider.chat(
                contents=[user_prompt],
                system_prompt=system_prompt,
                llm_config={"temperature": 0.4, "max_new_tokens": 4000},
            )

            content = result.get("content", "")

            # 가이드 타입별 제목 생성
            title_map = {
                GuideType.FAQ: "자주 묻는 질문 (FAQ)",
                GuideType.STUDY_GUIDE: "학습 가이드",
                GuideType.TIMELINE: "타임라인",
                GuideType.BRIEFING_DOC: "브리핑 문서",
                GuideType.KEY_CONCEPTS: "핵심 개념 사전",
                GuideType.TABLE_OF_CONTENTS: "문서 목차",
                GuideType.EXECUTIVE_SUMMARY: "Executive Summary",
                GuideType.ACTION_ITEMS: "액션 아이템",
            }

            return {
                "guide_type": guide_type.value,
                "title": title_map.get(guide_type, guide_type.value),
                "content": content,
                "document_names": doc_names,
            }

        except Exception as e:
            logger.error(f"가이드 생성 실패 ({guide_type}): {e}")
            raise

    async def generate_all_guides(
        self,
        doc_contexts: list[dict],
        guide_types: Optional[list[GuideType]] = None,
    ) -> list[dict]:
        """여러 가이드를 한번에 생성"""
        import asyncio

        if guide_types is None:
            guide_types = [
                GuideType.EXECUTIVE_SUMMARY,
                GuideType.KEY_CONCEPTS,
                GuideType.FAQ,
            ]

        tasks = [
            self.generate_guide(gt, doc_contexts)
            for gt in guide_types
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        guides = []
        for r in results:
            if isinstance(r, Exception):
                logger.error(f"가이드 생성 실패: {r}")
            else:
                guides.append(r)

        return guides


# 싱글톤
_guide_service: Optional[NotebookGuideService] = None


def get_notebook_guide_service() -> NotebookGuideService:
    global _guide_service
    if _guide_service is None:
        _guide_service = NotebookGuideService()
    return _guide_service
