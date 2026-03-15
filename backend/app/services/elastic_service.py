"""Elasticsearch 풀텍스트 검색 서비스

기능:
- 문서 인덱싱 (업로드 시 자동)
- BM25 기반 풀텍스트 검색
- 한국어 nori 분석기 지원
- 하이라이팅 (검색 결과 스니펫)
- Milvus 벡터 검색과 결합하여 Hybrid Search 구현
"""

import logging
from typing import Optional
from elasticsearch import AsyncElasticsearch
from ..config import get_settings

logger = logging.getLogger(__name__)


# ── 텍스트 청킹 유틸리티 (공용) ──────────

def split_text_chunks(
    text: str, chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[str]:
    """텍스트를 오버래핑 청크로 분할 (문장 경계 인식)

    ElasticService와 VectorStoreService 양쪽에서 동일한 청킹 결과를 사용합니다.
    """
    if not text or not text.strip():
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in [".\n", "\n\n", "\n", ". ", " "]:
                last_sep = text[start:end].rfind(sep)
                if last_sep > chunk_size // 2:
                    end = start + last_sep + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - chunk_overlap
    return chunks or [text[:chunk_size]]


# ── 인덱스 매핑 정의 ─────────────────────

INDEX_SETTINGS = {
    "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0,
        "analysis": {
            "analyzer": {
                "korean": {
                    "type": "custom",
                    "tokenizer": "nori_tokenizer",
                    "filter": ["lowercase", "nori_readingform"],
                },
                "default_analyzer": {
                    "type": "custom",
                    "tokenizer": "standard",
                    "filter": ["lowercase", "asciifolding"],
                },
            }
        },
    },
    "mappings": {
        "properties": {
            "doc_id": {"type": "keyword"},
            "filename": {"type": "text", "analyzer": "default_analyzer", "fields": {"raw": {"type": "keyword"}}},
            "content": {"type": "text", "analyzer": "default_analyzer"},
            "chunk_index": {"type": "integer"},
            "chunk_total": {"type": "integer"},
            "file_size": {"type": "long"},
            "status": {"type": "keyword"},
            "tags": {"type": "keyword"},
            "created_at": {"type": "date"},
        }
    },
}

# nori 플러그인이 설치된 경우의 매핑 (한국어 지원)
INDEX_SETTINGS_KOREAN = {
    **INDEX_SETTINGS,
    "mappings": {
        "properties": {
            **INDEX_SETTINGS["mappings"]["properties"],
            "content": {"type": "text", "analyzer": "korean"},
            "content_standard": {"type": "text", "analyzer": "default_analyzer"},
        }
    },
}


class ElasticService:
    """Elasticsearch 문서 검색 서비스"""

    CHUNK_SIZE = 1000      # 청크 크기 (문자)
    CHUNK_OVERLAP = 200    # 오버래핑

    def __init__(self):
        self.settings = get_settings()
        self._client: Optional[AsyncElasticsearch] = None
        self._korean_available = False

    @property
    def client(self) -> AsyncElasticsearch:
        if self._client is None:
            kwargs = {
                "hosts": [self.settings.elasticsearch_url],
                "request_timeout": 30,
            }
            if self.settings.elasticsearch_user:
                kwargs["basic_auth"] = (
                    self.settings.elasticsearch_user,
                    self.settings.elasticsearch_password,
                )
            self._client = AsyncElasticsearch(**kwargs)
        return self._client

    async def init_index(self):
        """인덱스 생성 (존재하지 않으면)"""
        index = self.settings.elasticsearch_index
        try:
            exists = await self.client.indices.exists(index=index)
            if not exists:
                # nori 플러그인 체크
                try:
                    plugins = await self.client.cat.plugins(format="json")
                    self._korean_available = any(
                        "analysis-nori" in str(p) for p in plugins
                    )
                except Exception:
                    self._korean_available = False

                settings = INDEX_SETTINGS_KOREAN if self._korean_available else INDEX_SETTINGS
                await self.client.indices.create(index=index, body=settings)
                logger.info(f"ES 인덱스 생성: {index} (한국어: {self._korean_available})")
            else:
                logger.info(f"ES 인덱스 존재: {index}")
        except Exception as e:
            logger.error(f"ES 인덱스 초기화 실패: {e}")
            raise

    async def index_document(
        self,
        doc_id: str,
        filename: str,
        content: str,
        file_size: int = 0,
        tags: Optional[list[str]] = None,
    ):
        """문서를 청크로 분할하여 인덱싱"""
        index = self.settings.elasticsearch_index
        chunks = self._split_chunks(content)

        operations = []
        for i, chunk in enumerate(chunks):
            doc = {
                "doc_id": doc_id,
                "filename": filename,
                "content": chunk,
                "chunk_index": i,
                "chunk_total": len(chunks),
                "file_size": file_size,
                "status": "ready",
                "tags": tags or [],
                "created_at": "now",
            }
            if self._korean_available:
                doc["content_standard"] = chunk

            operations.append({"index": {"_index": index, "_id": f"{doc_id}_chunk_{i}"}})
            operations.append(doc)

        if operations:
            await self.client.bulk(body=operations, refresh="wait_for")
            logger.info(f"ES 인덱싱 완료: {doc_id} ({len(chunks)} chunks)")

    async def search(
        self,
        query: str,
        doc_ids: Optional[list[str]] = None,
        top_k: int = 10,
        highlight: bool = True,
    ) -> list[dict]:
        """풀텍스트 검색 (BM25)

        Returns:
            [{"doc_id", "filename", "content", "chunk_index", "score", "highlight"}]
        """
        index = self.settings.elasticsearch_index
        must = [{"multi_match": {
            "query": query,
            "fields": ["content^3", "content_standard^2", "filename"],
            "type": "best_fields",
            "fuzziness": "AUTO",
        }}]

        filters = []
        if doc_ids:
            filters.append({"terms": {"doc_id": doc_ids}})

        body = {
            "query": {
                "bool": {
                    "must": must,
                    "filter": filters,
                }
            },
            "size": top_k,
            "_source": ["doc_id", "filename", "content", "chunk_index", "chunk_total"],
        }

        if highlight:
            body["highlight"] = {
                "fields": {"content": {"fragment_size": 300, "number_of_fragments": 2}},
                "pre_tags": ["<mark>"],
                "post_tags": ["</mark>"],
            }

        try:
            resp = await self.client.search(index=index, body=body)
            results = []
            for hit in resp["hits"]["hits"]:
                src = hit["_source"]
                results.append({
                    "doc_id": src["doc_id"],
                    "filename": src["filename"],
                    "content": src["content"],
                    "chunk_index": src.get("chunk_index", 0),
                    "score": hit["_score"],
                    "highlight": hit.get("highlight", {}).get("content", []),
                })
            return results
        except Exception as e:
            logger.error(f"ES 검색 실패: {e}")
            return []

    async def delete_document(self, doc_id: str):
        """문서의 모든 청크 삭제"""
        index = self.settings.elasticsearch_index
        try:
            await self.client.delete_by_query(
                index=index,
                body={"query": {"term": {"doc_id": doc_id}}},
                refresh="wait_for",
            )
            logger.info(f"ES 문서 삭제: {doc_id}")
        except Exception as e:
            logger.warning(f"ES 문서 삭제 실패: {e}")

    def _split_chunks(self, text: str) -> list[str]:
        """텍스트를 오버래핑 청크로 분할 (인스턴스 메서드 래퍼)"""
        return split_text_chunks(text, self.CHUNK_SIZE, self.CHUNK_OVERLAP)

    async def health_check(self) -> bool:
        try:
            info = await self.client.info()
            return True
        except Exception:
            return False

    async def close(self):
        if self._client:
            await self._client.close()
            self._client = None


# 싱글톤
_es_service: Optional[ElasticService] = None


def get_elastic_service() -> ElasticService:
    global _es_service
    if _es_service is None:
        _es_service = ElasticService()
    return _es_service
