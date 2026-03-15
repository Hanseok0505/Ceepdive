"""AI Provider 추상화 계층 - FabriX, Claude API, Bedrock API 지원

서비스 계층에서 직접 FabriX를 호출하는 대신 이 Provider를 통해 호출하면
설정에 따라 자동으로 적절한 AI 백엔드를 사용합니다.
"""

import logging
from abc import ABC, abstractmethod
from typing import Optional, AsyncIterator

from ..config import get_settings, AIProvider

logger = logging.getLogger(__name__)


# ── 공통 인터페이스 ────────────────────────────────────────

class BaseAIProvider(ABC):
    """모든 AI Provider가 구현해야 할 인터페이스"""

    @abstractmethod
    async def chat(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> dict:
        """채팅 메시지 생성 → dict(content, modelType, finishReason, ...)"""
        ...

    @abstractmethod
    async def chat_stream(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> AsyncIterator[str]:
        """스트리밍 채팅 → 토큰 단위 yield"""
        ...

    async def close(self):
        """리소스 정리 (선택적 구현)"""
        pass

    @property
    def provider_name(self) -> str:
        return self.__class__.__name__


# ── Claude API Provider (Anthropic Direct) ─────────────────

class ClaudeProvider(BaseAIProvider):
    """Anthropic Claude API를 직접 호출하는 Provider"""

    def __init__(self):
        self.settings = get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic(
                api_key=self.settings.anthropic_api_key,
            )
        return self._client

    def _build_messages(self, contents: list[str]) -> list[dict]:
        """contents 리스트를 Anthropic Messages API 형식으로 변환

        FabriX 호환: contents가 멀티턴이면 user/assistant 교대로 배치
        """
        messages = []
        for i, content in enumerate(contents):
            if not content.strip():
                continue
            # 마지막은 항상 user, 그 전은 교대로
            if i == len(contents) - 1:
                role = "user"
            else:
                role = "user" if i % 2 == 0 else "assistant"
            messages.append({"role": role, "content": content})

        # 메시지가 비어있으면 기본 메시지 추가
        if not messages:
            messages = [{"role": "user", "content": "Hello"}]

        return messages

    async def chat(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> dict:
        client = self._get_client()
        messages = self._build_messages(contents)

        kwargs = {
            "model": self.settings.claude_model,
            "max_tokens": self.settings.claude_max_tokens,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if llm_config:
            if "temperature" in llm_config:
                kwargs["temperature"] = llm_config["temperature"]
            if "max_new_tokens" in llm_config:
                kwargs["max_tokens"] = llm_config["max_new_tokens"]

        response = await client.messages.create(**kwargs)

        content_text = ""
        for block in response.content:
            if block.type == "text":
                content_text += block.text

        return {
            "content": content_text,
            "modelType": response.model,
            "finishReason": response.stop_reason,
            "reasoning_content": None,
            "content_references": [],
            "responseCode": "S20000",
        }

    async def chat_stream(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> AsyncIterator[str]:
        client = self._get_client()
        messages = self._build_messages(contents)

        kwargs = {
            "model": self.settings.claude_model,
            "max_tokens": self.settings.claude_max_tokens,
            "messages": messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        if llm_config:
            if "temperature" in llm_config:
                kwargs["temperature"] = llm_config["temperature"]
            if "max_new_tokens" in llm_config:
                kwargs["max_tokens"] = llm_config["max_new_tokens"]

        async with client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                yield text

    async def close(self):
        if self._client:
            await self._client.close()
            self._client = None


# ── AWS Bedrock Provider ───────────────────────────────────

class BedrockProvider(BaseAIProvider):
    """AWS Bedrock를 통해 Claude를 호출하는 Provider"""

    def __init__(self):
        self.settings = get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3
            session_kwargs = {
                "region_name": self.settings.aws_region,
            }
            if self.settings.aws_access_key_id:
                session_kwargs["aws_access_key_id"] = self.settings.aws_access_key_id
                session_kwargs["aws_secret_access_key"] = self.settings.aws_secret_access_key
            if self.settings.aws_session_token:
                session_kwargs["aws_session_token"] = self.settings.aws_session_token

            session = boto3.Session(**session_kwargs)
            self._client = session.client("bedrock-runtime")
        return self._client

    def _build_messages(self, contents: list[str]) -> list[dict]:
        """contents 리스트를 Bedrock Messages API 형식으로 변환"""
        messages = []
        for i, content in enumerate(contents):
            if not content.strip():
                continue
            if i == len(contents) - 1:
                role = "user"
            else:
                role = "user" if i % 2 == 0 else "assistant"
            messages.append({
                "role": role,
                "content": [{"type": "text", "text": content}],
            })
        if not messages:
            messages = [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]
        return messages

    async def chat(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> dict:
        import json
        import asyncio

        client = self._get_client()
        messages = self._build_messages(contents)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.settings.bedrock_max_tokens,
            "messages": messages,
        }
        if system_prompt:
            body["system"] = [{"type": "text", "text": system_prompt}]
        if llm_config:
            if "temperature" in llm_config:
                body["temperature"] = llm_config["temperature"]
            if "max_new_tokens" in llm_config:
                body["max_tokens"] = llm_config["max_new_tokens"]

        # boto3는 sync이므로 run_in_executor로 비동기 처리
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.invoke_model(
                modelId=self.settings.bedrock_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            ),
        )

        result = json.loads(response["body"].read())

        content_text = ""
        for block in result.get("content", []):
            if block.get("type") == "text":
                content_text += block["text"]

        return {
            "content": content_text,
            "modelType": result.get("model", self.settings.bedrock_model_id),
            "finishReason": result.get("stop_reason"),
            "reasoning_content": None,
            "content_references": [],
            "responseCode": "S20000",
        }

    async def chat_stream(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
    ) -> AsyncIterator[str]:
        import json
        import asyncio

        client = self._get_client()
        messages = self._build_messages(contents)

        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self.settings.bedrock_max_tokens,
            "messages": messages,
        }
        if system_prompt:
            body["system"] = [{"type": "text", "text": system_prompt}]
        if llm_config:
            if "temperature" in llm_config:
                body["temperature"] = llm_config["temperature"]
            if "max_new_tokens" in llm_config:
                body["max_tokens"] = llm_config["max_new_tokens"]

        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.invoke_model_with_response_stream(
                modelId=self.settings.bedrock_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            ),
        )

        event_stream = response.get("body")
        if event_stream:
            for event in event_stream:
                chunk = event.get("chunk")
                if chunk:
                    data = json.loads(chunk["bytes"])
                    if data.get("type") == "content_block_delta":
                        delta = data.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield delta.get("text", "")


# ── FabriX Provider (기존 FabriX Client 래핑) ──────────────

class FabrixProvider(BaseAIProvider):
    """기존 FabriX Client를 Provider 인터페이스로 래핑"""

    def __init__(self):
        from .fabrix_client import get_fabrix_client
        self.settings = get_settings()
        self.fabrix = get_fabrix_client()

    async def chat(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
        model_ids: Optional[list[str]] = None,
    ) -> dict:
        _model_ids = model_ids or [self.settings.default_chat_model_id]
        return await self.fabrix.chat(
            contents=contents,
            model_ids=_model_ids,
            system_prompt=system_prompt,
            is_stream=False,
            llm_config=llm_config,
        )

    async def chat_stream(
        self,
        contents: list[str],
        system_prompt: Optional[str] = None,
        llm_config: Optional[dict] = None,
        model_ids: Optional[list[str]] = None,
    ) -> AsyncIterator[str]:
        _model_ids = model_ids or [self.settings.default_chat_model_id]
        async for chunk in self.fabrix.chat_stream(
            contents=contents,
            model_ids=_model_ids,
            system_prompt=system_prompt,
            llm_config=llm_config,
        ):
            yield chunk

    async def close(self):
        await self.fabrix.close()


# ── Provider Factory (싱글톤) ──────────────────────────────

_ai_provider: Optional[BaseAIProvider] = None


def get_ai_provider() -> BaseAIProvider:
    """설정에 따라 적절한 AI Provider를 반환 (싱글톤)"""
    global _ai_provider
    if _ai_provider is None:
        settings = get_settings()
        if settings.ai_provider == AIProvider.CLAUDE:
            logger.info("AI Provider: Claude API (Anthropic Direct)")
            _ai_provider = ClaudeProvider()
        elif settings.ai_provider == AIProvider.BEDROCK:
            logger.info("AI Provider: AWS Bedrock")
            _ai_provider = BedrockProvider()
        else:
            logger.info("AI Provider: FabriX")
            _ai_provider = FabrixProvider()
    return _ai_provider


def reset_ai_provider():
    """Provider 재설정 (런타임 전환 시 사용)"""
    global _ai_provider
    _ai_provider = None
