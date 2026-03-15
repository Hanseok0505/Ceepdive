"""FabriX API 클라이언트 - 모든 FabriX API 호출을 관리"""

import httpx
import logging
from typing import Optional, AsyncIterator
from ..config import get_settings

logger = logging.getLogger(__name__)


class FabrixClient:
    """FabriX 플랫폼 API와 통신하는 HTTP 클라이언트"""

    def __init__(self):
        self.settings = get_settings()
        self.base_url = self.settings.fabrix_base_url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._client

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ── Chat APIs ──────────────────────────────────────

    async def get_models(self) -> list[dict]:
        """사용 가능한 대화 모델 목록 조회"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/chat/v1/models",
            headers=self.settings.fabrix_headers,
        )
        resp.raise_for_status()
        return resp.json()

    async def chat(
        self,
        contents: list[str],
        model_ids: list[str],
        system_prompt: Optional[str] = None,
        is_stream: bool = False,
        llm_config: Optional[dict] = None,
    ) -> dict:
        """채팅 메시지 생성"""
        client = await self._get_client()
        payload = {
            "modelIds": model_ids,
            "contents": contents,
            "isStream": is_stream,
        }
        if system_prompt:
            payload["systemPrompt"] = system_prompt
        if llm_config:
            payload["llmConfig"] = llm_config

        resp = await client.post(
            "/openapi/chat/v1/messages",
            headers=self.settings.fabrix_headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    async def chat_stream(
        self,
        contents: list[str],
        model_ids: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> AsyncIterator[str]:
        """스트리밍 채팅 응답"""
        client = await self._get_client()
        payload = {
            "modelIds": model_ids,
            "contents": contents,
            "isStream": True,
        }
        if system_prompt:
            payload["systemPrompt"] = system_prompt
        if llm_config:
            payload["llmConfig"] = llm_config

        async with client.stream(
            "POST",
            "/openapi/chat/v1/messages",
            headers=self.settings.fabrix_headers,
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_text():
                yield chunk

    async def get_all_models(self) -> list[dict]:
        """대화 모델 + 이미지 모델(I2T, T2I) 전체 목록 조회"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/chat/v1/all-models",
            headers=self.settings.fabrix_headers,
        )
        resp.raise_for_status()
        return resp.json()

    async def chat_with_models(
        self,
        contents: list[str],
        model_ids: list[str],
        system_prompt: Optional[str] = None,
        is_stream: bool = False,
        llm_config: Optional[dict] = None,
        files: Optional[list[tuple]] = None,
        message_config: Optional[dict] = None,
    ) -> dict:
        """멀티모달 채팅 - 대화/이미지 생성/이미지 분석 (messages-with-models)"""
        client = await self._get_client()
        import json as _json

        data = {
            "modelIds": _json.dumps(model_ids),
            "contents": _json.dumps(contents),
            "isStream": str(is_stream).lower(),
        }
        if system_prompt:
            data["systemPrompt"] = system_prompt
        if llm_config:
            data["llmConfig"] = _json.dumps(llm_config)
        if message_config:
            data["messageConfig"] = _json.dumps(message_config)

        request_files = {}
        if files:
            for fname, fcontent in files:
                request_files["files"] = (fname, fcontent)

        resp = await client.post(
            "/openapi/chat/v1/messages-with-models",
            headers=self.settings.fabrix_multipart_headers,
            data=data,
            files=request_files if request_files else None,
        )
        resp.raise_for_status()
        return resp.json()

    # ── Agent APIs ─────────────────────────────────────

    async def get_agents(self, keyword: str = "", page: int = 1, limit: int = 10) -> dict:
        """사용 가능한 Agent 목록 조회"""
        client = await self._get_client()
        params = {"page": page, "limit": limit}
        if keyword:
            params["keyword"] = keyword
        resp = await client.get(
            "/openapi/agent-chat/v1/agents",
            headers=self.settings.fabrix_headers,
            params=params,
        )
        resp.raise_for_status()
        return resp.json()

    async def agent_chat(
        self,
        agent_id: str,
        contents: list[str],
        filters: Optional[list[dict]] = None,
        additional_info: Optional[dict] = None,
    ) -> dict:
        """Agent를 통한 대화"""
        client = await self._get_client()
        headers = {**self.settings.fabrix_headers}
        payload = {"contents": contents}
        if filters:
            payload["filters"] = filters
        if additional_info:
            payload["additional_information"] = additional_info

        resp = await client.post(
            f"/openapi/agent-chat/v1/agent-messages",
            headers=headers,
            json=payload,
            params={"agentId": agent_id},
        )
        resp.raise_for_status()
        return resp.json()

    async def agent_chat_with_file(
        self,
        agent_id: str,
        file_content: bytes,
        filename: str,
        contents: list[str],
    ) -> dict:
        """Agent에 파일과 함께 대화"""
        client = await self._get_client()
        files = {"file": (filename, file_content)}
        data = {"contents": str(contents)}

        resp = await client.post(
            f"/openapi/agent-chat/v1/agent-messages/file",
            headers=self.settings.fabrix_multipart_headers,
            files=files,
            data=data,
            params={"agentId": agent_id},
        )
        resp.raise_for_status()
        return resp.json()

    # ── RAG Chat APIs ──────────────────────────────────

    async def get_rag_models(self) -> list[dict]:
        """RAG 채팅에 사용 가능한 모델 목록 조회"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/rag-chat/v1/models",
            headers=self.settings.fabrix_headers,
        )
        resp.raise_for_status()
        return resp.json()

    async def get_knowledges(
        self, keyword: str = "", page: int = 1, limit: int = 10
    ) -> dict:
        """사용 가능한 Knowledge 목록 조회"""
        client = await self._get_client()
        params = {"page": page, "limit": limit}
        if keyword:
            params["keyword"] = keyword
        resp = await client.get(
            "/openapi/rag-chat/v1/knowledges",
            headers=self.settings.fabrix_headers,
            params=params,
        )
        resp.raise_for_status()
        return resp.json()

    async def upload_rag_file(self, file_content: bytes, filename: str) -> dict:
        """RAG용 문서 파일 업로드"""
        client = await self._get_client()
        files = {"file": (filename, file_content)}
        resp = await client.post(
            "/openapi/rag-chat/v1/file",
            headers=self.settings.fabrix_multipart_headers,
            files=files,
        )
        resp.raise_for_status()
        return resp.json()

    async def request_embedding(self, file_uuid: str) -> dict:
        """업로드된 파일에 대해 임베딩 요청"""
        client = await self._get_client()
        resp = await client.post(
            "/openapi/rag-chat/v1/embedding",
            headers=self.settings.fabrix_headers,
            json={"fileUuid": file_uuid},
        )
        resp.raise_for_status()
        return resp.json()

    async def get_embedding_status(self, file_uuid: str) -> dict:
        """임베딩 처리 상태 확인"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/rag-chat/v1/embedding",
            headers=self.settings.fabrix_headers,
            params={"fileUuid": file_uuid},
        )
        resp.raise_for_status()
        return resp.json()

    async def rag_chat(
        self,
        contents: list[str],
        model_ids: list[str],
        knowledge_asset_id: Optional[str] = None,
        embed_file_uuid: Optional[str] = None,
        doc_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        is_stream: bool = False,
        llm_config: Optional[dict] = None,
    ) -> dict:
        """RAG 기반 채팅 - Knowledge 또는 임베딩 파일 활용"""
        client = await self._get_client()
        payload = {
            "modelIds": model_ids,
            "contents": contents,
            "isStream": is_stream,
        }
        if knowledge_asset_id:
            payload["knowledgeAssetId"] = knowledge_asset_id
        if embed_file_uuid:
            payload["embedFileUuid"] = embed_file_uuid
        if doc_id:
            payload["docId"] = doc_id
        if system_prompt:
            payload["systemPrompt"] = system_prompt
        if llm_config:
            payload["llmConfig"] = llm_config

        resp = await client.post(
            "/openapi/rag-chat/v1/messages",
            headers=self.settings.fabrix_headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    # ── Knowledge APIs ─────────────────────────────────

    async def knowledge_search(
        self,
        asset_id: str,
        query: str,
        filters: Optional[list[dict]] = None,
        additional_info: Optional[dict] = None,
    ) -> dict:
        """Knowledge 기반 검색"""
        client = await self._get_client()
        payload = {"query": query}
        if filters:
            payload["filters"] = filters
        if additional_info:
            payload["additionalInformation"] = additional_info

        resp = await client.post(
            f"/openapi/knowledge/v1/knowledge-retrieval/assets/{asset_id}/search",
            headers=self.settings.fabrix_headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    # ── File Translation / Summary APIs ────────────────

    async def get_translation_models(self) -> list[dict]:
        """번역/요약에 사용 가능한 모델 목록 조회"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/translation-summary/v1/models",
            headers=self.settings.fabrix_headers,
        )
        resp.raise_for_status()
        return resp.json()

    async def upload_for_translation_summary(
        self,
        file_content: bytes,
        filename: str,
        req_type: str = "paragraph-basic",
        model_id: Optional[str] = None,
    ) -> dict:
        """번역/요약을 위한 파일 업로드"""
        client = await self._get_client()
        files = {"file": (filename, file_content)}
        data = {"reqType": req_type}
        if model_id:
            data["modelId"] = model_id

        resp = await client.post(
            "/openapi/translation-summary/v1/file-messages",
            headers=self.settings.fabrix_multipart_headers,
            files=files,
            data=data,
        )
        resp.raise_for_status()
        return resp.json()

    async def get_translation_status(self, document_id: str, message_id: int) -> dict:
        """번역/요약 처리 상태 확인"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/translation-summary/v1/file-messages/status",
            headers=self.settings.fabrix_headers,
            params={"documentId": document_id, "messageId": message_id},
        )
        resp.raise_for_status()
        return resp.json()

    async def download_translation_result(self, file_uuid: str) -> bytes:
        """번역 결과 파일 다운로드"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/translation-summary/v1/file-messages",
            headers=self.settings.fabrix_headers,
            params={"fileUuid": file_uuid},
        )
        resp.raise_for_status()
        return resp.content

    # ── Security Filter APIs ───────────────────────────

    async def security_filter_check(
        self,
        content: str,
        user_ip: str = "0.0.0.0",
        target_model: str = "INTERNAL",
        target_service: str = "GENAI",
    ) -> dict:
        """보안 필터 체크"""
        client = await self._get_client()
        payload = {
            "content": content,
            "user_ip": user_ip,
            "target_model": target_model,
            "target_service": target_service,
        }
        resp = await client.post(
            "/openapi/filter/v1/check",
            headers=self.settings.fabrix_headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    # ── LLM Serving APIs ──────────────────────────────

    async def get_llm_models(self) -> list[dict]:
        """LLM Serving에 사용 가능한 모델 목록 조회"""
        client = await self._get_client()
        resp = await client.get(
            "/openapi/llm/v1/models",
            headers=self.settings.fabrix_headers,
        )
        resp.raise_for_status()
        return resp.json()

    async def llm_direct_call(
        self,
        model_endpoint: str,
        messages: list[dict],
        stream: bool = False,
        temperature: float = 0.7,
        max_completion_tokens: Optional[int] = None,
    ) -> dict:
        """LLM 직접 호출 (필터링 미적용)"""
        client = await self._get_client()
        payload = {
            "model": "/mnt/models",
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
        }
        if max_completion_tokens:
            payload["max_completion_tokens"] = max_completion_tokens

        resp = await client.post(
            f"/openapi/llm/{model_endpoint}",
            headers=self.settings.fabrix_headers,
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


# 싱글톤 인스턴스
_fabrix_client: Optional[FabrixClient] = None


def get_fabrix_client() -> FabrixClient:
    global _fabrix_client
    if _fabrix_client is None:
        _fabrix_client = FabrixClient()
    return _fabrix_client
