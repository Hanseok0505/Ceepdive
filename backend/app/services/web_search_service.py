"""Web Search 통합 RAG 서비스

Perplexity 벤치마킹:
- 실시간 웹 검색으로 RAG 컨텍스트 보강
- 검색 결과를 소스로 인용
- 문서 내용 + 웹 정보 융합 답변

지원 검색 백엔드:
- DuckDuckGo (무료, API 키 불필요)
- 향후: Google Custom Search, Bing Search 확장 가능
"""

import logging
import re
from typing import Optional
from dataclasses import dataclass, asdict
import httpx

logger = logging.getLogger(__name__)


@dataclass
class WebSearchResult:
    """단일 웹 검색 결과"""
    title: str
    url: str
    snippet: str
    source: str = ""  # 도메인

    def to_dict(self):
        return asdict(self)


class WebSearchService:
    """웹 검색 통합 서비스"""

    SEARCH_API_URL = "https://api.duckduckgo.com/"
    # html.duckduckgo.com 대신 lite 버전 사용
    LITE_SEARCH_URL = "https://lite.duckduckgo.com/lite/"
    MAX_RESULTS = 5
    TIMEOUT = 10

    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.TIMEOUT,
                follow_redirects=True,
                headers={
                    "User-Agent": "DeepDive-RAG/1.0 (Document Analysis Service)"
                },
            )
        return self._client

    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """DuckDuckGo 인스턴트 답변 API로 검색

        Args:
            query: 검색 쿼리
            max_results: 최대 결과 수

        Returns:
            검색 결과 리스트
        """
        results = []
        try:
            # DuckDuckGo Instant Answer API (JSON)
            resp = await self.client.get(
                self.SEARCH_API_URL,
                params={
                    "q": query,
                    "format": "json",
                    "no_html": "1",
                    "skip_disambig": "1",
                },
            )
            resp.raise_for_status()
            data = resp.json()

            # Abstract (위키백과 등 주요 소스)
            if data.get("Abstract"):
                results.append(WebSearchResult(
                    title=data.get("Heading", query),
                    url=data.get("AbstractURL", ""),
                    snippet=data["Abstract"][:500],
                    source=data.get("AbstractSource", ""),
                ))

            # Related Topics
            for topic in data.get("RelatedTopics", [])[:max_results - len(results)]:
                if isinstance(topic, dict) and topic.get("Text"):
                    results.append(WebSearchResult(
                        title=topic.get("Text", "")[:100],
                        url=topic.get("FirstURL", ""),
                        snippet=topic.get("Text", "")[:300],
                        source=self._extract_domain(topic.get("FirstURL", "")),
                    ))

            # Results (직접 검색 결과)
            for item in data.get("Results", [])[:max_results - len(results)]:
                if isinstance(item, dict) and item.get("Text"):
                    results.append(WebSearchResult(
                        title=item.get("Text", "")[:100],
                        url=item.get("FirstURL", ""),
                        snippet=item.get("Text", "")[:300],
                        source=self._extract_domain(item.get("FirstURL", "")),
                    ))

        except Exception as e:
            logger.warning(f"DuckDuckGo 검색 실패: {e}")

        return results[:max_results]

    def build_search_augmented_context(
        self,
        web_results: list[WebSearchResult],
        doc_contexts: list[dict],
    ) -> list[dict]:
        """웹 검색 결과를 문서 컨텍스트에 통합

        웹 결과를 추가 소스로 포함하여 Citation Service에서 활용 가능하게 합니다.
        """
        augmented = list(doc_contexts)

        for i, result in enumerate(web_results):
            augmented.append({
                "document_id": f"web_{i+1}",
                "filename": f"🌐 {result.title[:50]}",
                "content": f"출처: {result.url}\n\n{result.snippet}",
                "is_web_source": True,
                "url": result.url,
                "source": result.source,
            })

        return augmented

    def generate_search_queries(
        self, user_query: str, doc_names: Optional[list[str]] = None
    ) -> list[str]:
        """사용자 질문에서 효과적인 검색 쿼리 생성

        원본 쿼리를 검색에 적합한 형태로 변환합니다.
        """
        queries = [user_query]

        # 너무 긴 경우 핵심 키워드만 추출
        if len(user_query) > 100:
            # 한글 명사구 추출 (간단한 규칙 기반)
            keywords = re.findall(r"[가-힣]{2,}|[a-zA-Z]{3,}|[\d]+", user_query)
            if keywords:
                queries.append(" ".join(keywords[:8]))

        # 문서 컨텍스트가 있으면 문서 주제 + 질문 결합
        if doc_names:
            main_topic = doc_names[0].replace(".pdf", "").replace(".docx", "")
            queries.append(f"{main_topic} {user_query[:50]}")

        return queries[:3]

    def _extract_domain(self, url: str) -> str:
        """URL에서 도메인 추출"""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(url)
            return parsed.netloc or ""
        except Exception:
            return ""

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()


# 싱글톤
_web_search_service: Optional[WebSearchService] = None


def get_web_search_service() -> WebSearchService:
    global _web_search_service
    if _web_search_service is None:
        _web_search_service = WebSearchService()
    return _web_search_service
