"""글로벌 에러 핸들링, 요청 로깅, 보안 헤더 미들웨어

KISA 보안 가이드 적용:
- SR2: 보안 응답 헤더 자동 추가
- SR4: 에러 메시지 민감정보 마스킹
"""

import time
import logging
import traceback
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .security import sanitize_error_message, SECURITY_HEADERS

logger = logging.getLogger(__name__)

# FabriX 에러 코드 매핑
FABRIX_ERROR_MESSAGES = {
    "R20001": "API 호출에 필요한 파라미터가 부족합니다.",
    "R20003": "API 호출 중 오류가 발생했습니다.",
    "R20004": "API 요청 시간이 초과되었습니다.",
    "R20005": "응답 생성 토큰 제한을 초과했습니다.",
    "R40001": "요청 파라미터 유효성 검사 오류입니다.",
    "R40002": "지원되지 않는 모델입니다.",
    "R40004": "요청 완료 토큰 제한을 초과했습니다.",
    "R40008": "보안 필터에 의해 차단되었습니다.",
    "R40009": "요청 시간이 초과되었습니다.",
    "R40010": "LLM 요청이 너무 많습니다. 잠시 후 재시도하세요.",
    "R40011": "LLM 요청 시간이 초과되었습니다.",
    "R40051": "콘텐츠를 찾을 수 없습니다.",
    "R40053": "모델이 존재하지 않거나 권한이 없습니다.",
    "R40054": "콘텐츠 또는 시스템 프롬프트가 필터에 의해 차단되었습니다.",
    "R50000": "서버 내부 오류가 발생했습니다.",
    "R50002": "보안 필터 서비스 오류입니다.",
    "R50004": "LLM 요청 오류입니다.",
    "R50005": "LLM 응답 파싱 오류입니다.",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """보안 응답 헤더 자동 추가 미들웨어 (SR2)"""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        for header, value in SECURITY_HEADERS.items():
            response.headers[header] = value
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """요청/응답 로깅 및 처리 시간 측정 미들웨어 (SR4: 민감정보 제외)"""

    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        request_id = f"{int(start_time * 1000)}"

        # SR4: URL 경로만 로깅 (쿼리 파라미터 제외하여 민감정보 노출 방지)
        safe_path = request.url.path
        logger.info(f"[{request_id}] {request.method} {safe_path}")

        try:
            response = await call_next(request)
            elapsed = round(time.time() - start_time, 3)
            logger.info(f"[{request_id}] {response.status_code} ({elapsed}s)")
            response.headers["X-Request-Id"] = request_id
            response.headers["X-Process-Time"] = str(elapsed)
            return response
        except Exception as e:
            elapsed = round(time.time() - start_time, 3)
            # SR4: 에러 로그에도 마스킹 적용
            logger.error(
                f"[{request_id}] 500 ({elapsed}s) - {sanitize_error_message(str(e))}"
            )
            raise


async def fabrix_error_handler(request: Request, exc: Exception):
    """FabriX API 오류를 사용자 친화적 메시지로 변환 (SR4: 민감정보 마스킹)"""
    error_str = str(exc)

    # FabriX 응답 코드 감지
    for code, message in FABRIX_ERROR_MESSAGES.items():
        if code in error_str:
            status_code = 502 if code.startswith("R5") else 400
            return JSONResponse(
                status_code=status_code,
                content={
                    "detail": message,
                    "error_code": code,
                    # SR4: 원본 에러 메시지 마스킹 처리
                },
            )

    # httpx 에러 처리
    if "httpx" in error_str.lower() or "connect" in error_str.lower():
        return JSONResponse(
            status_code=502,
            content={
                "detail": "AI 서비스에 연결할 수 없습니다. 네트워크 설정을 확인하세요.",
            },
        )

    # SR4: 상세 에러는 서버 로그에만 기록, 클라이언트에는 일반 메시지만 반환
    logger.error(f"Unhandled error: {traceback.format_exc()}")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "서버 내부 오류가 발생했습니다.",
        },
    )
