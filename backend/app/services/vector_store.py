"""Milvus 벡터 스토어 서비스

기능:
- 문서 임베딩 저장 및 검색
- 시맨틱 유사도 검색 (코사인 유사도)
- Elasticsearch BM25와 결합하여 Hybrid Search 구현
- 컬렉션 자동 생성 및 인덱스 관리
"""

import logging
from typing import Optional
from ..config import get_settings

logger = logging.getLogger(__name__)

# pymilvus는 런타임에 임포트 (설치 안 된 환경 대응)
try:
    from pymilvus import (
        connections,
        Collection,
        CollectionSchema,
        FieldSchema,
        DataType,
        utility,
    )
    MILVUS_AVAILABLE = True
except ImportError:
    MILVUS_AVAILABLE = False
    logger.warning("pymilvus 미설치 — Milvus 벡터 검색 비활성화")


class VectorStoreService:
    """Milvus 벡터 임베딩 저장소"""

    def __init__(self):
        self.settings = get_settings()
        self._collection: Optional[object] = None
        self._connected = False

    async def connect(self):
        """Milvus 서버 연결"""
        if not MILVUS_AVAILABLE:
            logger.warning("pymilvus 미설치 — 벡터 검색 비활성화")
            return

        try:
            connections.connect(
                alias="default",
                host=self.settings.milvus_host,
                port=self.settings.milvus_port,
            )
            self._connected = True
            logger.info(
                f"Milvus 연결 성공: {self.settings.milvus_host}:{self.settings.milvus_port}"
            )
            await self._ensure_collection()
        except Exception as e:
            logger.error(f"Milvus 연결 실패: {e}")
            self._connected = False

    async def _ensure_collection(self):
        """컬렉션 생성 (존재하지 않으면)"""
        if not self._connected:
            return

        collection_name = self.settings.milvus_collection
        dim = self.settings.embedding_dim

        if utility.has_collection(collection_name):
            self._collection = Collection(collection_name)
            self._collection.load()
            logger.info(f"Milvus 컬렉션 로드: {collection_name}")
            return

        # 스키마 정의
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=200),
            FieldSchema(name="doc_id", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dim),
        ]
        schema = CollectionSchema(
            fields=fields,
            description="DeepDive 문서 임베딩 벡터 스토어",
        )

        self._collection = Collection(
            name=collection_name,
            schema=schema,
        )

        # IVF_FLAT 인덱스 생성 (범용, 적절한 속도/정확도)
        index_params = {
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": 128},
        }
        self._collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )
        self._collection.load()
        logger.info(f"Milvus 컬렉션 생성: {collection_name} (dim={dim})")

    async def insert_embeddings(
        self,
        doc_id: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> int:
        """문서 청크 임베딩 저장

        Args:
            doc_id: 문서 ID
            chunks: 텍스트 청크 리스트 (참조용, Milvus에는 저장 안 함)
            embeddings: 청크별 임베딩 벡터 리스트

        Returns:
            저장된 벡터 수
        """
        if not self._connected or self._collection is None:
            logger.warning("Milvus 미연결 — 임베딩 저장 건너뜀")
            return 0

        if len(embeddings) == 0:
            return 0

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(embeddings))]
        doc_ids = [doc_id] * len(embeddings)
        chunk_indices = list(range(len(embeddings)))

        try:
            self._collection.insert([
                ids,
                doc_ids,
                chunk_indices,
                embeddings,
            ])
            self._collection.flush()
            logger.info(f"Milvus 임베딩 저장: {doc_id} ({len(embeddings)} vectors)")
            return len(embeddings)
        except Exception as e:
            logger.error(f"Milvus 임베딩 저장 실패: {e}")
            return 0

    async def search(
        self,
        query_embedding: list[float],
        doc_ids: Optional[list[str]] = None,
        top_k: int = 10,
    ) -> list[dict]:
        """시맨틱 유사도 검색

        Args:
            query_embedding: 쿼리 임베딩 벡터
            doc_ids: 검색 대상 문서 ID 필터 (None이면 전체)
            top_k: 반환할 최대 결과 수

        Returns:
            [{"doc_id", "chunk_index", "score"}]
        """
        if not self._connected or self._collection is None:
            return []

        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 16},
        }

        # doc_id 필터 표현식
        expr = None
        if doc_ids:
            quoted = ", ".join(f'"{d}"' for d in doc_ids)
            expr = f"doc_id in [{quoted}]"

        try:
            results = self._collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["doc_id", "chunk_index"],
            )

            hits = []
            for result in results[0]:
                hits.append({
                    "id": result.id,
                    "doc_id": result.entity.get("doc_id"),
                    "chunk_index": result.entity.get("chunk_index"),
                    "score": float(result.score),
                })
            return hits
        except Exception as e:
            logger.error(f"Milvus 검색 실패: {e}")
            return []

    async def delete_document(self, doc_id: str):
        """문서의 모든 임베딩 삭제"""
        if not self._connected or self._collection is None:
            return

        try:
            self._collection.delete(expr=f'doc_id == "{doc_id}"')
            logger.info(f"Milvus 문서 삭제: {doc_id}")
        except Exception as e:
            logger.warning(f"Milvus 문서 삭제 실패: {e}")

    async def health_check(self) -> bool:
        """Milvus 연결 상태 확인"""
        if not MILVUS_AVAILABLE or not self._connected:
            return False
        try:
            utility.list_collections()
            return True
        except Exception:
            return False

    async def get_collection_stats(self) -> dict:
        """컬렉션 통계 조회"""
        if not self._connected or self._collection is None:
            return {"status": "disconnected", "num_entities": 0}

        try:
            self._collection.flush()
            return {
                "status": "connected",
                "collection": self.settings.milvus_collection,
                "num_entities": self._collection.num_entities,
                "dim": self.settings.embedding_dim,
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def close(self):
        """연결 종료"""
        if self._connected:
            try:
                if self._collection:
                    self._collection.release()
                connections.disconnect("default")
                self._connected = False
                logger.info("Milvus 연결 종료")
            except Exception as e:
                logger.warning(f"Milvus 종료 실패: {e}")


# ── 임베딩 생성 헬퍼 ──────────────────────

class EmbeddingProvider:
    """AI 프로바이더를 통한 임베딩 생성

    지원:
    - Bedrock Titan Embeddings
    - OpenAI-compatible embedding API
    - 향후: Claude 임베딩 (출시 시)
    """

    def __init__(self):
        self.settings = get_settings()

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """텍스트 리스트를 임베딩 벡터로 변환

        현재 Bedrock Titan Embeddings V2를 기본으로 사용.
        설정에 따라 다른 프로바이더도 지원 가능.
        """
        provider = self.settings.ai_provider.upper()

        if provider == "BEDROCK":
            return await self._embed_bedrock(texts)
        else:
            # Claude/FabriX는 임베딩 API가 없으므로 Bedrock 폴백
            # 또는 로컬 sentence-transformers 사용
            return await self._embed_local(texts)

    async def _embed_bedrock(self, texts: list[str]) -> list[list[float]]:
        """AWS Bedrock Titan Embeddings"""
        import json
        try:
            import boto3
            client = boto3.client(
                "bedrock-runtime",
                region_name=self.settings.aws_region,
            )

            embeddings = []
            for text in texts:
                # 텍스트 길이 제한 (Titan은 8192 토큰)
                truncated = text[:8000]
                response = client.invoke_model(
                    modelId="amazon.titan-embed-text-v2:0",
                    body=json.dumps({
                        "inputText": truncated,
                        "dimensions": self.settings.embedding_dim,
                    }),
                )
                result = json.loads(response["body"].read())
                embeddings.append(result["embedding"])

            return embeddings

        except Exception as e:
            logger.error(f"Bedrock 임베딩 실패: {e}")
            return []

    async def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """로컬 sentence-transformers 임베딩 (폴백)

        sentence-transformers가 설치되지 않은 경우 빈 리스트 반환.
        """
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("intfloat/multilingual-e5-large")
            # e5 모델은 "query: " 또는 "passage: " 프리픽스 권장
            prefixed = [f"passage: {t}" for t in texts]
            vectors = model.encode(prefixed, normalize_embeddings=True)
            return [v.tolist() for v in vectors]
        except ImportError:
            logger.warning("sentence-transformers 미설치 — 임베딩 건너뜀")
            return []
        except Exception as e:
            logger.error(f"로컬 임베딩 실패: {e}")
            return []

    async def embed_query(self, query: str) -> list[float]:
        """검색 쿼리를 임베딩 벡터로 변환"""
        provider = self.settings.ai_provider.upper()

        if provider == "BEDROCK":
            results = await self._embed_bedrock([query])
            return results[0] if results else []

        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("intfloat/multilingual-e5-large")
            vector = model.encode(f"query: {query}", normalize_embeddings=True)
            return vector.tolist()
        except Exception:
            return []


# 싱글톤
_vector_store: Optional[VectorStoreService] = None
_embedding_provider: Optional[EmbeddingProvider] = None


def get_vector_store() -> VectorStoreService:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreService()
    return _vector_store


def get_embedding_provider() -> EmbeddingProvider:
    global _embedding_provider
    if _embedding_provider is None:
        _embedding_provider = EmbeddingProvider()
    return _embedding_provider
