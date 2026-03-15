"""RAG 서비스 - Hybrid Search (Elasticsearch BM25 + Milvus Semantic)

검색 파이프라인:
1. Elasticsearch BM25 풀텍스트 검색 → 키워드 매칭 결과
2. Milvus 시맨틱 벡터 검색 → 의미 유사도 결과
3. Reciprocal Rank Fusion (RRF) 스코어 융합
4. 상위 K개 청크를 컨텍스트로 AI에 전달
5. 인용 기반 응답 생성

AI Provider 패턴:
- FabriX: RAG Chat API 사용 (기존 호환)
- Claude/Bedrock: Hybrid Search 컨텍스트 주입
"""

import logging
from typing import Optional
from ..config import get_settings, AIProvider
from ..models.schemas import ChatResponse, KnowledgeSearchResult
from .ai_provider import get_ai_provider

logger = logging.getLogger(__name__)


class RAGService:
    """Hybrid Search 기반 RAG 질의응답 서비스"""

    # RRF 파라미터
    RRF_K = 60  # Reciprocal Rank Fusion 상수

    def __init__(self):
        self.settings = get_settings()

    @property
    def provider(self):
        return get_ai_provider()

    # ── RAG 질의응답 ────────────────────

    async def rag_query(
        self,
        query: str,
        document_ids: Optional[list[str]] = None,
        knowledge_asset_id: Optional[str] = None,
        embed_file_uuid: Optional[str] = None,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> ChatResponse:
        """RAG 기반 질의응답 — Hybrid Search 적용"""
        default_prompt = (
            "당신은 전문적인 문서 분석 AI 어시스턴트입니다. "
            "제공된 문서 내용을 기반으로 정확하고 상세한 답변을 제공하세요. "
            "각 주장에 [소스N] 형식으로 출처를 표시하세요. "
            "문서에 없는 내용은 추측하지 말고 '문서에서 해당 정보를 찾을 수 없습니다'라고 답하세요."
        )
        sys_prompt = system_prompt or default_prompt

        # FabriX인 경우: 기존 RAG Chat API 사용
        if self.settings.ai_provider == AIProvider.FABRIX:
            return await self._fabrix_rag_query(
                query, document_ids, knowledge_asset_id,
                embed_file_uuid, model_id, sys_prompt,
            )

        # Claude/Bedrock: Hybrid Search로 컨텍스트 구성
        return await self._hybrid_rag_query(query, document_ids, sys_prompt)

    async def _hybrid_rag_query(
        self, query: str, document_ids: Optional[list[str]], system_prompt: str,
    ) -> ChatResponse:
        """Hybrid Search (ES + Milvus) 기반 RAG"""
        # 1. Hybrid Search로 관련 청크 검색
        search_results = await self.hybrid_search(
            query=query,
            doc_ids=document_ids,
            top_k=8,
        )

        # 2. 검색 결과를 컨텍스트로 구성
        if search_results:
            context_parts = []
            for i, result in enumerate(search_results):
                source_label = f"[소스{i+1}]"
                filename = result.get("filename", "unknown")
                content = result.get("content", "")
                context_parts.append(
                    f"{source_label} {filename} (chunk {result.get('chunk_index', 0)}):\n{content}"
                )
            doc_context = "\n\n---\n\n".join(context_parts)
            full_query = f"[참조 문서]\n{doc_context}\n\n[질문]\n{query}"
        else:
            # 검색 결과 없으면 DB에서 직접 조회
            full_query = await self._build_direct_context(query, document_ids)

        # 3. AI 호출
        try:
            result = await self.provider.chat(
                contents=[full_query],
                system_prompt=system_prompt,
            )
            return ChatResponse(
                content=result.get("content", ""),
                model_type=result.get("modelType"),
                finish_reason=result.get("finishReason"),
                reasoning_content=result.get("reasoning_content"),
                references=result.get("content_references", []),
                response_code=result.get("responseCode"),
            )
        except Exception as e:
            logger.error(f"Hybrid RAG 질의 실패: {e}")
            raise

    async def _build_direct_context(
        self, query: str, document_ids: Optional[list[str]],
    ) -> str:
        """검색 결과 없을 시 DB에서 직접 텍스트 조회"""
        from .document_service import get_document_service
        doc_service = get_document_service()

        doc_context = ""
        if document_ids:
            for doc_id in document_ids:
                text = await doc_service.get_document_text(doc_id)
                if text:
                    doc = await doc_service.get_document(doc_id)
                    fname = doc.filename if doc else "unknown"
                    doc_context += f"\n\n--- {fname} ---\n{text[:10000]}"

        if doc_context:
            return f"[참조 문서]{doc_context}\n\n[질문]\n{query}"
        return query

    # ── Hybrid Search ────────────────────

    async def hybrid_search(
        self,
        query: str,
        doc_ids: Optional[list[str]] = None,
        top_k: int = 10,
        es_weight: float = 0.4,
        milvus_weight: float = 0.6,
    ) -> list[dict]:
        """Elasticsearch BM25 + Milvus Semantic Hybrid Search

        Args:
            query: 검색 쿼리
            doc_ids: 필터링할 문서 ID 목록
            top_k: 반환 결과 수
            es_weight: BM25 스코어 가중치
            milvus_weight: 시맨틱 스코어 가중치

        Returns:
            RRF로 융합된 검색 결과 리스트
        """
        es_results = []
        milvus_results = []

        # 1. Elasticsearch BM25 검색 (병렬)
        try:
            from .elastic_service import get_elastic_service
            es = get_elastic_service()
            es_results = await es.search(
                query=query,
                doc_ids=doc_ids,
                top_k=top_k * 2,  # 더 많이 가져와서 융합
            )
        except Exception as e:
            logger.warning(f"ES 검색 실패 (폴백): {e}")

        # 2. Milvus 시맨틱 검색 (병렬)
        try:
            from .vector_store import get_vector_store, get_embedding_provider
            embedding_provider = get_embedding_provider()
            query_embedding = await embedding_provider.embed_query(query)

            if query_embedding:
                vector_store = get_vector_store()
                milvus_results = await vector_store.search(
                    query_embedding=query_embedding,
                    doc_ids=doc_ids,
                    top_k=top_k * 2,
                )
        except Exception as e:
            logger.warning(f"Milvus 검색 실패 (폴백): {e}")

        # 3. RRF 스코어 융합
        fused = self._reciprocal_rank_fusion(
            es_results, milvus_results, es_weight, milvus_weight
        )

        # 4. ES 결과에서 content 매핑 (Milvus는 content 없음)
        es_content_map = {}
        for r in es_results:
            key = f"{r['doc_id']}_chunk_{r.get('chunk_index', 0)}"
            es_content_map[key] = {
                "content": r.get("content", ""),
                "filename": r.get("filename", ""),
                "highlight": r.get("highlight", []),
            }

        # 5. 결과 구성
        final_results = []
        for item in fused[:top_k]:
            key = f"{item['doc_id']}_chunk_{item.get('chunk_index', 0)}"
            es_data = es_content_map.get(key, {})
            final_results.append({
                "doc_id": item["doc_id"],
                "chunk_index": item.get("chunk_index", 0),
                "score": item["fused_score"],
                "es_score": item.get("es_score", 0),
                "milvus_score": item.get("milvus_score", 0),
                "content": es_data.get("content", ""),
                "filename": es_data.get("filename", ""),
                "highlight": es_data.get("highlight", []),
            })

        return final_results

    def _reciprocal_rank_fusion(
        self,
        es_results: list[dict],
        milvus_results: list[dict],
        es_weight: float,
        milvus_weight: float,
    ) -> list[dict]:
        """Reciprocal Rank Fusion (RRF) 스코어 융합

        RRF(d) = Σ weight / (k + rank(d))
        """
        score_map: dict[str, dict] = {}

        # ES 결과 RRF 스코어
        for rank, result in enumerate(es_results):
            key = f"{result['doc_id']}_chunk_{result.get('chunk_index', 0)}"
            rrf_score = es_weight / (self.RRF_K + rank + 1)
            if key not in score_map:
                score_map[key] = {
                    "doc_id": result["doc_id"],
                    "chunk_index": result.get("chunk_index", 0),
                    "fused_score": 0,
                    "es_score": result.get("score", 0),
                    "milvus_score": 0,
                }
            score_map[key]["fused_score"] += rrf_score

        # Milvus 결과 RRF 스코어
        for rank, result in enumerate(milvus_results):
            key = f"{result['doc_id']}_chunk_{result.get('chunk_index', 0)}"
            rrf_score = milvus_weight / (self.RRF_K + rank + 1)
            if key not in score_map:
                score_map[key] = {
                    "doc_id": result["doc_id"],
                    "chunk_index": result.get("chunk_index", 0),
                    "fused_score": 0,
                    "es_score": 0,
                    "milvus_score": result.get("score", 0),
                }
            score_map[key]["fused_score"] += rrf_score
            score_map[key]["milvus_score"] = result.get("score", 0)

        # 융합 스코어 기준 정렬
        fused = sorted(score_map.values(), key=lambda x: x["fused_score"], reverse=True)
        return fused

    # ── Knowledge Search ────────────────

    async def knowledge_search(
        self,
        query: str,
        asset_id: Optional[str] = None,
        filters: Optional[list[dict]] = None,
    ) -> list[KnowledgeSearchResult]:
        """Knowledge 검색 — Hybrid Search 기반"""
        if self.settings.ai_provider == AIProvider.FABRIX:
            return await self._fabrix_knowledge_search(query, asset_id, filters)

        # Hybrid Search 사용
        results = await self.hybrid_search(query=query, top_k=10)
        return [
            KnowledgeSearchResult(
                id=f"{r['doc_id']}_chunk_{r['chunk_index']}",
                content=r.get("content", ""),
                title=r.get("filename", ""),
                filename=r.get("filename", ""),
                rank_score=r.get("score", 0),
            )
            for r in results
        ]

    # ── 일반 채팅 ────────────────────

    async def chat(
        self,
        message: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        conversation_history: Optional[list[dict]] = None,
        llm_config: Optional[dict] = None,
    ) -> ChatResponse:
        """일반 채팅 (RAG 없이)"""
        contents = []
        if conversation_history:
            for msg in conversation_history:
                contents.append(msg.get("content", ""))
        contents.append(message)

        if self.settings.ai_provider == AIProvider.FABRIX:
            return await self._fabrix_chat(contents, model_id, system_prompt, llm_config)

        try:
            result = await self.provider.chat(
                contents=contents,
                system_prompt=system_prompt,
                llm_config=llm_config,
            )
            return ChatResponse(
                content=result.get("content", ""),
                model_type=result.get("modelType"),
                finish_reason=result.get("finishReason"),
                reasoning_content=result.get("reasoning_content"),
                references=result.get("content_references", []),
                response_code=result.get("responseCode"),
            )
        except Exception as e:
            logger.error(f"Provider 채팅 실패: {e}")
            raise

    # ── FabriX 호환 ────────────────────

    async def _fabrix_rag_query(
        self, query, document_ids, knowledge_asset_id,
        embed_file_uuid, model_id, system_prompt,
    ) -> ChatResponse:
        """FabriX RAG Chat API (기존 호환)"""
        from .fabrix_client import get_fabrix_client
        from .document_service import get_document_service
        fabrix = get_fabrix_client()
        doc_service = get_document_service()

        model_ids = [model_id or self.settings.default_rag_model_id]

        if document_ids and not embed_file_uuid:
            for doc_id in document_ids:
                doc = await doc_service.get_document(doc_id)
                if doc and hasattr(doc, "embed_file_uuid") and doc.embed_file_uuid:
                    embed_file_uuid = doc.embed_file_uuid
                    break

        asset_id = knowledge_asset_id or self.settings.default_knowledge_asset_id
        try:
            result = await fabrix.rag_chat(
                contents=[query],
                model_ids=model_ids,
                knowledge_asset_id=asset_id if not embed_file_uuid else None,
                embed_file_uuid=embed_file_uuid,
                system_prompt=system_prompt,
                is_stream=False,
            )
            return ChatResponse(
                content=result.get("content", ""),
                model_type=result.get("modelType"),
                finish_reason=result.get("finishReason"),
                reasoning_content=result.get("reasoning_content"),
                references=result.get("content_references", []),
                response_code=result.get("responseCode"),
            )
        except Exception as e:
            logger.error(f"FabriX RAG 질의 실패: {e}")
            raise

    async def _fabrix_knowledge_search(
        self, query, asset_id, filters,
    ) -> list[KnowledgeSearchResult]:
        from .fabrix_client import get_fabrix_client
        fabrix = get_fabrix_client()
        target_asset_id = asset_id or self.settings.default_knowledge_asset_id
        if not target_asset_id:
            raise ValueError("Knowledge Asset ID가 설정되지 않았습니다.")
        try:
            result = await fabrix.knowledge_search(
                asset_id=target_asset_id, query=query, filters=filters,
            )
            items = result if isinstance(result, list) else result.get("items", [])
            return [
                KnowledgeSearchResult(
                    id=str(item.get("id", "")),
                    content=item.get("content", ""),
                    title=item.get("title"),
                    filename=item.get("filename"),
                    url=item.get("url"),
                    rank_score=float(item.get("rankScore", 0) or 0),
                )
                for item in items
            ]
        except Exception as e:
            logger.error(f"Knowledge 검색 실패: {e}")
            raise

    async def _fabrix_chat(self, contents, model_id, system_prompt, llm_config):
        from .fabrix_client import get_fabrix_client
        fabrix = get_fabrix_client()
        model_ids = [model_id or self.settings.default_chat_model_id]
        try:
            result = await fabrix.chat(
                contents=contents, model_ids=model_ids,
                system_prompt=system_prompt, is_stream=False, llm_config=llm_config,
            )
            return ChatResponse(
                content=result.get("content", ""),
                model_type=result.get("modelType"),
                finish_reason=result.get("finishReason"),
                reasoning_content=result.get("reasoning_content"),
                references=result.get("content_references", []),
                response_code=result.get("responseCode"),
            )
        except Exception as e:
            logger.error(f"FabriX 채팅 실패: {e}")
            raise


# 싱글톤
_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service
