"""번역/요약 서비스 - FabriX Translation/Summary API 연동"""

import asyncio
import logging
from typing import Optional
from ..config import get_settings
from .fabrix_client import get_fabrix_client

logger = logging.getLogger(__name__)


class TranslationService:
    """파일 번역 및 요약 처리 서비스"""

    def __init__(self):
        self.settings = get_settings()
        self.fabrix = get_fabrix_client()

    async def get_models(self) -> list[dict]:
        """번역/요약에 사용 가능한 모델 목록 조회"""
        return await self.fabrix.get_translation_models()

    async def summarize_file(
        self,
        file_content: bytes,
        filename: str,
        style: str = "paragraph-basic",
        model_id: Optional[str] = None,
    ) -> dict:
        """파일 내용을 요약 (비동기 처리 후 결과 폴링)"""
        # 1) 파일 업로드 + 요약 요청
        result = await self.fabrix.upload_for_translation_summary(
            file_content=file_content,
            filename=filename,
            req_type=style,
            model_id=model_id,
        )
        document_id = result.get("documentId")
        message_id = result.get("messageId")

        if not document_id or message_id is None:
            raise ValueError("번역/요약 요청 실패: documentId 또는 messageId 없음")

        # 2) 상태 폴링
        return await self._poll_status(document_id, message_id)

    async def translate_file(
        self,
        file_content: bytes,
        filename: str,
        style: str = "basic",
        model_id: Optional[str] = None,
    ) -> dict:
        """파일 번역 (비동기 처리 후 결과 폴링)"""
        result = await self.fabrix.upload_for_translation_summary(
            file_content=file_content,
            filename=filename,
            req_type=style,
            model_id=model_id,
        )
        document_id = result.get("documentId")
        message_id = result.get("messageId")

        if not document_id or message_id is None:
            raise ValueError("번역 요청 실패: documentId 또는 messageId 없음")

        return await self._poll_status(document_id, message_id)

    async def _poll_status(
        self,
        document_id: str,
        message_id: int,
        max_attempts: int = 120,
        interval: float = 3.0,
    ) -> dict:
        """처리 완료될 때까지 상태 폴링"""
        for attempt in range(max_attempts):
            await asyncio.sleep(interval)
            try:
                status_result = await self.fabrix.get_translation_status(
                    document_id, message_id
                )
                status = status_result.get("status", "").upper()

                if status == "SUCCESS":
                    return {
                        "status": "success",
                        "content": status_result.get("content", ""),
                        "document_id": document_id,
                        "message_id": message_id,
                        "filename": status_result.get("fileName"),
                        "analyze_type": status_result.get("analyzeType"),
                    }
                elif status == "ERROR":
                    return {
                        "status": "error",
                        "content": status_result.get("content", "처리 중 오류 발생"),
                        "document_id": document_id,
                    }
                # PROCESS 상태일 때는 진행률을 로깅
                elif status == "PROCESS":
                    progress = status_result.get("content", "")
                    logger.info(f"번역/요약 진행 중: {progress}")
            except Exception as e:
                logger.warning(f"상태 확인 실패 (시도 {attempt + 1}): {e}")

        return {
            "status": "timeout",
            "content": "처리 시간이 초과되었습니다.",
            "document_id": document_id,
        }

    async def download_translation_file(self, file_uuid: str) -> bytes:
        """번역 결과 파일 다운로드"""
        return await self.fabrix.download_translation_result(file_uuid)


# 싱글톤
_translation_service: Optional[TranslationService] = None


def get_translation_service() -> TranslationService:
    global _translation_service
    if _translation_service is None:
        _translation_service = TranslationService()
    return _translation_service
