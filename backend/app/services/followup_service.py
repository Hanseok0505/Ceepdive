"""Follow-up Question 추천 서비스

Perplexity / Google AI Overview 벤치마킹:
- 대화 맥락 기반 후속 질문 3~5개 자동 생성
- 문서 내용의 미탐색 영역 기반 추천
- 질문 다양성 확보 (깊이, 범위, 비교, 적용)
"""

import logging
from typing import Optional
from ..config import get_settings, AIProvider
from .ai_provider import get_ai_provider

logger = logging.getLogger(__name__)


class FollowUpService:
    """대화 맥락 기반 후속 질문 생성"""

    FOLLOW_UP_PROMPT = """당신은 사용자의 후속 질문을 추천하는 전문가입니다.

다음 대화 맥락을 분석하고, 사용자가 다음으로 물어볼 만한 관련 질문 4개를 생성하세요.

질문 생성 규칙:
1. **심화 질문** (1개): 현재 답변의 특정 부분을 더 깊이 파고드는 질문
2. **확장 질문** (1개): 관련 주제나 영역으로 시야를 넓히는 질문
3. **비교/대조 질문** (1개): 다른 관점이나 대안과 비교하는 질문
4. **실용/적용 질문** (1개): 실제 활용이나 구체적 실행 방안에 대한 질문

형식: 각 질문을 한 줄에 하나씩, 번호 없이, 질문만 작성하세요.
질문은 구체적이고 간결하게 (20자~60자), 한국어로 작성하세요.
"""

    async def generate_follow_ups(
        self,
        query: str,
        response: str,
        conversation_history: Optional[list[dict]] = None,
        document_names: Optional[list[str]] = None,
    ) -> list[str]:
        """후속 질문 추천 생성

        Args:
            query: 사용자의 원래 질문
            response: AI의 답변
            conversation_history: 이전 대화 기록
            document_names: 참조 중인 문서 이름 목록

        Returns:
            추천 질문 리스트 (최대 4개)
        """
        settings = get_settings()
        provider = get_ai_provider()

        # 맥락 구성
        context_parts = []

        if conversation_history:
            recent = conversation_history[-6:]  # 최근 3턴
            for msg in recent:
                role = msg.get("role", "user")
                content = msg.get("content", "")[:200]
                context_parts.append(f"[{role}] {content}")

        if document_names:
            context_parts.append(f"참조 문서: {', '.join(document_names[:5])}")

        context_parts.append(f"[사용자 질문] {query}")
        context_parts.append(f"[AI 답변] {response[:1500]}")

        context = "\n".join(context_parts)

        try:
            result = await provider.chat(
                contents=[f"대화 맥락:\n{context}\n\n위 맥락을 기반으로 후속 질문 4개를 생성하세요."],
                system_prompt=self.FOLLOW_UP_PROMPT,
                llm_config={"temperature": 0.7, "max_new_tokens": 300},
            )

            raw_text = result.get("content", "")
            questions = self._parse_questions(raw_text)

            return questions[:4]

        except Exception as e:
            logger.warning(f"후속 질문 생성 실패: {e}")
            return self._fallback_questions(query)

    def _parse_questions(self, text: str) -> list[str]:
        """AI 응답에서 질문 리스트 파싱"""
        lines = text.strip().split("\n")
        questions = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # 번호/불릿 제거
            import re
            line = re.sub(r"^[\d]+[.)]\s*", "", line)
            line = re.sub(r"^[-•*]\s*", "", line)
            line = re.sub(r"^\*\*.*?\*\*:?\s*", "", line)  # **심화 질문**: 제거
            line = line.strip()

            if len(line) >= 10 and line.endswith("?"):
                questions.append(line)
            elif len(line) >= 10 and "?" in line:
                # "질문?" 형태
                q_part = line[:line.rindex("?") + 1]
                questions.append(q_part)

        return questions

    def _fallback_questions(self, query: str) -> list[str]:
        """AI 호출 실패 시 기본 후속 질문"""
        return [
            f"'{query}'에 대해 더 구체적으로 알려주세요",
            "이 내용과 관련된 사례가 있나요?",
            "이 주제의 장단점은 무엇인가요?",
            "실제 적용할 때 주의할 점은 무엇인가요?",
        ]


# 싱글톤
_followup_service: Optional[FollowUpService] = None


def get_followup_service() -> FollowUpService:
    global _followup_service
    if _followup_service is None:
        _followup_service = FollowUpService()
    return _followup_service
