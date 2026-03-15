"""Citation & Source Grounding 서비스

NotebookLM 벤치마킹:
- 응답 내 인라인 인용 번호 ([1], [2]) 삽입
- 인용된 출처 문서의 원문 위치(스니펫) 추적
- 근거 기반 응답 (hallucination 방지)

Perplexity 벤치마킹:
- 참조 소스 메타데이터 포함
- 각 인용의 신뢰도(relevance) 점수
"""

import re
import logging
from typing import Optional
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)


@dataclass
class CitationSource:
    """단일 인용 소스"""
    index: int                  # [1], [2] 번호
    document_id: str
    document_name: str
    snippet: str                # 원문에서 추출한 관련 텍스트
    page_or_section: str = ""   # 페이지/섹션 위치 (가능한 경우)
    relevance_score: float = 0.0
    char_offset_start: int = 0  # 원문 내 시작 위치
    char_offset_end: int = 0    # 원문 내 끝 위치

    def to_dict(self):
        return asdict(self)


@dataclass
class GroundedResponse:
    """인용 기반 응답"""
    content: str                              # 인라인 인용이 포함된 응답 텍스트
    citations: list[CitationSource] = field(default_factory=list)
    grounding_score: float = 0.0             # 전체 근거 점수 (0~1)
    ungrounded_claims: list[str] = field(default_factory=list)  # 근거 없는 주장들

    def to_dict(self):
        return {
            "content": self.content,
            "citations": [c.to_dict() for c in self.citations],
            "grounding_score": self.grounding_score,
            "ungrounded_claims": self.ungrounded_claims,
        }


class CitationService:
    """인용 및 출처 근거 서비스

    문서 컨텍스트와 AI 응답을 분석하여 인라인 인용을 생성합니다.
    """

    # 문서를 청크로 분할할 때의 기본 크기
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 100
    MAX_CHUNKS_PER_DOC = 50
    MAX_CITATIONS = 20
    SNIPPET_CONTEXT_CHARS = 300

    def build_citation_prompt(
        self,
        query: str,
        doc_contexts: list[dict],
        focus_mode: str = "balanced",
    ) -> tuple[str, str]:
        """인용 기반 응답을 유도하는 프롬프트 생성

        Returns:
            (system_prompt, user_prompt) 튜플
        """
        focus_instructions = self._get_focus_instructions(focus_mode)

        system_prompt = f"""당신은 정확하고 근거 있는 답변을 제공하는 전문 문서 분석 AI입니다.

핵심 규칙:
1. 반드시 제공된 소스 문서의 내용만을 근거로 답변하세요.
2. 각 주장이나 정보에는 반드시 인라인 인용 번호를 붙이세요: [소스N]
3. 소스에 없는 내용은 "소스에서 확인되지 않은 내용입니다"라고 명시하세요.
4. 여러 소스에서 확인되는 내용은 모든 관련 소스를 인용하세요: [소스1][소스3]
5. 직접 인용 시 따옴표를 사용하세요.

인용 형식:
- 사실 기반 주장: "AI 시장은 2025년까지 1900억 달러 규모에 달할 것으로 예상됩니다 [소스1]."
- 다중 소스 뒷받침: "이 기술은 성능과 효율성 모두에서 개선을 보여줍니다 [소스1][소스2]."
- 직접 인용: '소스에 따르면 "혁신적인 접근법" [소스3]이라고 설명하고 있습니다.'

{focus_instructions}

답변 마지막에 반드시 다음 형식으로 소스 목록을 작성하세요:

---
**소스 목록:**
[소스1] 문서명 - 관련 섹션 요약
[소스2] 문서명 - 관련 섹션 요약
"""

        # 소스 컨텍스트 구성
        source_blocks = []
        for i, ctx in enumerate(doc_contexts, 1):
            doc_name = ctx.get("filename", f"문서 {i}")
            content = ctx.get("content", "")
            # 청크 단위로 소스 번호 부여
            chunks = self._split_into_chunks(content)
            for j, chunk in enumerate(chunks[:self.MAX_CHUNKS_PER_DOC]):
                source_blocks.append(
                    f"[소스{i}] (문서: {doc_name}, 섹션 {j+1})\n{chunk}"
                )

        sources_text = "\n\n".join(source_blocks)

        user_prompt = f"""다음 소스 문서들을 기반으로 질문에 답변하세요.

=== 소스 문서 ===
{sources_text}

=== 질문 ===
{query}

인라인 인용([소스N])을 반드시 포함하여 답변하세요."""

        return system_prompt, user_prompt

    def extract_citations(
        self,
        response_text: str,
        doc_contexts: list[dict],
    ) -> GroundedResponse:
        """AI 응답에서 인용 정보를 추출하고 검증

        Args:
            response_text: AI가 생성한 응답 텍스트
            doc_contexts: [{"document_id": ..., "filename": ..., "content": ...}]

        Returns:
            GroundedResponse with parsed citations
        """
        citations = []
        citation_pattern = re.compile(r"\[소스(\d+)\]")
        cited_indices = set()

        # 응답에서 모든 인용 번호 추출
        for match in citation_pattern.finditer(response_text):
            idx = int(match.group(1))
            cited_indices.add(idx)

        # 각 인용에 대해 소스 매칭
        for idx in sorted(cited_indices):
            if idx < 1 or idx > len(doc_contexts):
                continue

            ctx = doc_contexts[idx - 1]
            doc_id = ctx.get("document_id", "")
            doc_name = ctx.get("filename", f"문서 {idx}")
            content = ctx.get("content", "")

            # 인용 주변 텍스트에서 가장 관련성 높은 스니펫 찾기
            snippet, offset_start, offset_end, relevance = self._find_best_snippet(
                response_text, idx, content
            )

            if len(citations) < self.MAX_CITATIONS:
                citations.append(CitationSource(
                    index=idx,
                    document_id=doc_id,
                    document_name=doc_name,
                    snippet=snippet,
                    relevance_score=relevance,
                    char_offset_start=offset_start,
                    char_offset_end=offset_end,
                ))

        # 근거 점수 계산
        grounding_score = self._calculate_grounding_score(
            response_text, citations, doc_contexts
        )

        # 근거 없는 주장 탐지
        ungrounded = self._detect_ungrounded_claims(response_text, cited_indices)

        return GroundedResponse(
            content=response_text,
            citations=citations,
            grounding_score=grounding_score,
            ungrounded_claims=ungrounded,
        )

    def _split_into_chunks(self, text: str) -> list[str]:
        """텍스트를 오버래핑 청크로 분할"""
        chunks = []
        start = 0
        while start < len(text) and len(chunks) < self.MAX_CHUNKS_PER_DOC:
            end = start + self.CHUNK_SIZE
            # 문장 경계에서 자르기
            if end < len(text):
                for sep in [". ", ".\n", "\n\n", "\n", " "]:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > self.CHUNK_SIZE // 2:
                        end = start + last_sep + len(sep)
                        break
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.CHUNK_OVERLAP
        return chunks

    def _find_best_snippet(
        self,
        response_text: str,
        source_idx: int,
        doc_content: str,
    ) -> tuple[str, int, int, float]:
        """인용 주변 텍스트와 가장 유사한 원문 스니펫 찾기"""
        if not doc_content:
            return ("", 0, 0, 0.0)

        # 인용 번호 주변 텍스트 추출
        pattern = re.compile(rf"\[소스{source_idx}\]")
        matches = list(pattern.finditer(response_text))
        if not matches:
            return (doc_content[:self.SNIPPET_CONTEXT_CHARS], 0, self.SNIPPET_CONTEXT_CHARS, 0.3)

        # 첫 번째 인용 주변의 응답 텍스트
        match = matches[0]
        ctx_start = max(0, match.start() - 200)
        ctx_end = min(len(response_text), match.end() + 200)
        context_text = response_text[ctx_start:ctx_end]

        # 인용 마커 제거
        context_clean = re.sub(r"\[소스\d+\]", "", context_text).strip()

        # 키워드 기반 매칭으로 원문에서 관련 부분 찾기
        keywords = self._extract_keywords(context_clean)

        best_score = 0.0
        best_start = 0
        best_end = min(len(doc_content), self.SNIPPET_CONTEXT_CHARS)

        # 슬라이딩 윈도우로 최적 스니펫 탐색
        window_size = self.SNIPPET_CONTEXT_CHARS
        step = window_size // 4

        for i in range(0, max(1, len(doc_content) - window_size), step):
            window = doc_content[i:i + window_size].lower()
            score = sum(1 for kw in keywords if kw in window) / max(len(keywords), 1)
            if score > best_score:
                best_score = score
                best_start = i
                best_end = min(i + window_size, len(doc_content))

        snippet = doc_content[best_start:best_end].strip()
        if best_start > 0:
            snippet = "..." + snippet
        if best_end < len(doc_content):
            snippet = snippet + "..."

        return (snippet, best_start, best_end, min(best_score * 1.5, 1.0))

    def _extract_keywords(self, text: str) -> list[str]:
        """텍스트에서 의미 있는 키워드 추출"""
        # 한글, 영문, 숫자 단어 추출
        words = re.findall(r"[가-힣]{2,}|[a-zA-Z]{3,}|\d+", text.lower())
        # 불용어 제거
        stopwords = {"the", "and", "for", "are", "was", "this", "that", "with",
                     "from", "have", "has", "not", "but", "all", "can",
                     "것이", "있는", "하는", "위한", "대한", "통해", "따라", "있습니다"}
        return [w for w in words if w not in stopwords]

    def _calculate_grounding_score(
        self,
        response_text: str,
        citations: list[CitationSource],
        doc_contexts: list[dict],
    ) -> float:
        """응답의 전체 근거 점수 계산 (0.0 ~ 1.0)"""
        if not citations:
            return 0.0

        # 문장 단위로 인용 커버리지 확인
        sentences = re.split(r"[.!?。]\s", response_text)
        total = len(sentences)
        grounded = 0

        for sent in sentences:
            if re.search(r"\[소스\d+\]", sent):
                grounded += 1
            elif len(sent.strip()) < 20:
                # 짧은 문장(접속사 등)은 면제
                grounded += 1

        coverage = grounded / max(total, 1)

        # 인용 다양성 점수
        unique_docs = len(set(c.document_id for c in citations if c.document_id))
        diversity = min(unique_docs / max(len(doc_contexts), 1), 1.0)

        # 평균 관련성 점수
        avg_relevance = (
            sum(c.relevance_score for c in citations) / len(citations)
            if citations else 0.0
        )

        # 가중 평균
        return round(coverage * 0.5 + diversity * 0.2 + avg_relevance * 0.3, 3)

    def _detect_ungrounded_claims(
        self,
        response_text: str,
        cited_indices: set[int],
    ) -> list[str]:
        """근거 없는 주장 탐지"""
        ungrounded = []
        # 소스 목록 섹션 제거
        main_text = re.split(r"---\s*\n\*\*소스 목록", response_text)[0]
        sentences = re.split(r"[.!?。]\s", main_text)

        for sent in sentences:
            sent = sent.strip()
            if not sent or len(sent) < 30:
                continue
            # 인용이 없는 사실적 주장 탐지
            if not re.search(r"\[소스\d+\]", sent):
                # 사실적 주장 패턴 (숫자, 통계, 단정적 표현)
                fact_patterns = [
                    r"\d+%", r"\d+억", r"\d+만", r"\$\d+",
                    r"에 따르면", r"으로 나타났", r"것으로 확인",
                    r"증가했", r"감소했", r"달성했", r"기록했",
                ]
                if any(re.search(p, sent) for p in fact_patterns):
                    ungrounded.append(sent[:100])

        return ungrounded[:5]  # 최대 5개

    def _get_focus_instructions(self, focus_mode: str) -> str:
        """분석 포커스 모드별 추가 지시"""
        modes = {
            "academic": """학술적 분석 모드:
- 논리적 구조와 근거의 타당성을 중시하세요
- 방법론, 데이터, 결론의 연결성을 검증하세요
- 한계점과 향후 연구 방향을 포함하세요
- 인용은 최대한 정확하게 원문을 참조하세요""",

            "executive": """경영진 브리핑 모드:
- 핵심 인사이트와 비즈니스 영향에 집중하세요
- 의사결정에 필요한 데이터 포인트를 강조하세요
- 리스크와 기회를 명확히 구분하세요
- 실행 가능한 권고사항을 포함하세요""",

            "technical": """기술 심층 분석 모드:
- 아키텍처, 알고리즘, 구현 세부사항에 집중하세요
- 기술적 트레이드오프와 제약사항을 분석하세요
- 성능 메트릭과 벤치마크 데이터를 강조하세요
- 코드 예시나 다이어그램 제안을 포함하세요""",

            "creative": """창의적 분석 모드:
- 기존 관점을 넘어서는 새로운 시각을 제시하세요
- 문서 간 숨겨진 연결고리를 발견하세요
- 미래 시나리오와 가능성을 탐색하세요
- 비유와 스토리텔링으로 인사이트를 전달하세요""",

            "balanced": """균형 잡힌 분석 모드:
- 객관적이고 균형 잡힌 시각을 유지하세요
- 다양한 관점을 공정하게 다루세요
- 핵심 사실과 맥락을 모두 포함하세요""",
        }
        return modes.get(focus_mode, modes["balanced"])


# 싱글톤
_citation_service: Optional[CitationService] = None


def get_citation_service() -> CitationService:
    global _citation_service
    if _citation_service is None:
        _citation_service = CitationService()
    return _citation_service
