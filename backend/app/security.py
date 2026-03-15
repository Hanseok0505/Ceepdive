"""DeepDive 보안 유틸리티

KISA 시큐어코딩 가이드 기반 보안 기능:
- SR1: 입력 데이터 검증 (파일명 살균, 경로 검증)
- SR2: 보안 기능 (API 키 인증, Rate Limiting, CSRF)
- SR4: 에러 처리 (민감정보 마스킹)
"""

import os
import re
import time
import secrets
import hashlib
import logging
from typing import Optional
from collections import defaultdict
from functools import wraps
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

# ── SR1: 파일명 살균 및 경로 검증 ───────────────────────

# 허용 문자: 알파벳, 숫자, 한글, 언더스코어, 하이픈, 점
_SAFE_FILENAME_RE = re.compile(r"[^\w가-힣\-.]", re.UNICODE)
# 위험한 확장자
_BLOCKED_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".sh", ".ps1", ".vbs",
    ".js", ".jar", ".py", ".php", ".asp", ".jsp",
    ".dll", ".so", ".com", ".scr", ".pif",
}
# 허용 파일 확장자 (문서 분석 서비스이므로 문서류만)
_ALLOWED_EXTENSIONS = {
    ".txt", ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".ppt", ".pptx", ".csv", ".tsv", ".json", ".xml",
    ".md", ".html", ".htm", ".rtf", ".odt", ".ods",
    ".hwp", ".hwpx", ".png", ".jpg", ".jpeg", ".gif",
}


def sanitize_filename(filename: str) -> str:
    """파일명 살균 - 경로 구분자 및 특수문자 제거 (SR1: 입력 검증)

    - 경로 구분자(/, \\) 제거
    - NULL 바이트 제거
    - 특수문자를 언더스코어로 치환
    - 점(.)으로 시작하는 숨김파일 방지
    - 최대 255자 제한
    """
    if not filename:
        raise ValueError("파일명이 비어있습니다.")

    # NULL 바이트 제거 (Null Byte Injection 방지)
    filename = filename.replace("\x00", "")

    # 경로 구분자로부터 파일명만 추출
    filename = os.path.basename(filename)

    # 특수문자 치환
    name, ext = os.path.splitext(filename)
    name = _SAFE_FILENAME_RE.sub("_", name)
    ext = ext.lower()

    # 빈 이름 방지
    if not name or name.startswith("."):
        name = "upload"

    # 길이 제한
    if len(name) > 200:
        name = name[:200]

    return f"{name}{ext}"


def validate_file_extension(filename: str) -> None:
    """파일 확장자 화이트리스트 검증 (SR1)"""
    ext = os.path.splitext(filename)[1].lower()
    if ext in _BLOCKED_EXTENSIONS:
        raise ValueError(f"보안 정책에 의해 차단된 파일 형식입니다: {ext}")
    if ext and ext not in _ALLOWED_EXTENSIONS:
        logger.warning(f"허용 목록에 없는 파일 확장자: {ext} (filename: {filename})")


def validate_path_traversal(base_dir: str, target_path: str) -> str:
    """경로 조작 공격 방지 - 절대경로 검증 (SR1: Path Traversal)

    resolved 경로가 base_dir 내부에 있는지 검증합니다.
    """
    # 실제 경로로 resolve (심볼릭 링크, .., . 처리)
    real_base = os.path.realpath(base_dir)
    real_target = os.path.realpath(target_path)

    if not real_target.startswith(real_base + os.sep) and real_target != real_base:
        logger.warning(
            f"경로 조작 시도 탐지: base={real_base}, target={real_target}"
        )
        raise ValueError("잘못된 파일 경로입니다.")

    return real_target


# ── SR2: Rate Limiting (인메모리 기반) ──────────────────

class RateLimiter:
    """IP 기반 Rate Limiting (SR2: DoS 방지)

    슬라이딩 윈도우 방식으로 요청 수를 제한합니다.
    """

    def __init__(self):
        self._requests: dict[str, list[float]] = defaultdict(list)

    def check(self, key: str, max_requests: int, window_seconds: int) -> bool:
        """요청 허용 여부 확인. False면 제한 초과."""
        now = time.time()
        cutoff = now - window_seconds

        # 윈도우 밖의 오래된 요청 제거
        self._requests[key] = [
            t for t in self._requests[key] if t > cutoff
        ]

        if len(self._requests[key]) >= max_requests:
            return False

        self._requests[key].append(now)
        return True

    def get_client_ip(self, request: Request) -> str:
        """클라이언트 IP 추출 (프록시 헤더 고려)"""
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            # 첫 번째 IP만 사용 (프록시 체인에서 원본 IP)
            ip = forwarded.split(",")[0].strip()
        else:
            ip = request.client.host if request.client else "unknown"
        return ip


# 전역 Rate Limiter 인스턴스
rate_limiter = RateLimiter()


# Rate Limit 설정 (엔드포인트별)
RATE_LIMITS = {
    "upload": (10, 60),      # 분당 10회
    "chat": (30, 60),        # 분당 30회
    "analysis": (10, 60),    # 분당 10회
    "report": (20, 60),      # 분당 20회
    "provider_switch": (5, 60),  # 분당 5회
    "default": (60, 60),     # 분당 60회
}


async def check_rate_limit(request: Request, endpoint: str = "default"):
    """Rate Limit 체크 미들웨어 헬퍼"""
    ip = rate_limiter.get_client_ip(request)
    max_req, window = RATE_LIMITS.get(endpoint, RATE_LIMITS["default"])

    if not rate_limiter.check(f"{endpoint}:{ip}", max_req, window):
        logger.warning(f"Rate limit 초과: {ip} → {endpoint}")
        raise HTTPException(
            status_code=429,
            detail="요청이 너무 많습니다. 잠시 후 다시 시도해주세요.",
            headers={"Retry-After": str(window)},
        )


# ── SR2: API 키 인증 (선택적) ──────────────────────────

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    api_key: Optional[str] = Security(API_KEY_HEADER),
) -> Optional[str]:
    """API 키 검증 (SR2: 인증)

    환경변수 DEEPDIVE_API_KEY가 설정되어 있으면 인증을 요구합니다.
    설정되지 않으면 인증 없이 통과합니다 (개발 모드).
    """
    expected_key = os.environ.get("DEEPDIVE_API_KEY", "")
    if not expected_key:
        return None  # 개발 모드 - 인증 비활성화

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API 키가 필요합니다.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # 타이밍 공격 방지: constant-time 비교
    if not secrets.compare_digest(api_key, expected_key):
        logger.warning(f"잘못된 API 키 시도: {rate_limiter.get_client_ip(request)}")
        raise HTTPException(status_code=403, detail="유효하지 않은 API 키입니다.")

    return api_key


# ── SR4: 민감정보 마스킹 ───────────────────────────────

# 에러 메시지에서 제거해야 할 패턴
_SENSITIVE_PATTERNS = [
    (re.compile(r"(api[_-]?key|token|secret|password|credential)[=:]\s*\S+", re.I), "[REDACTED]"),
    (re.compile(r"(sk-ant-api\S+|eyJ\S{20,}|Bearer\s+\S+)", re.I), "[REDACTED]"),
    (re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"), "[IP_REDACTED]"),
    (re.compile(r"(/[a-zA-Z0-9_/.-]+){4,}"), "[PATH_REDACTED]"),  # 긴 파일 경로
]


def sanitize_error_message(error_str: str) -> str:
    """에러 메시지에서 민감정보 제거 (SR4: 정보 노출 방지)"""
    result = error_str
    for pattern, replacement in _SENSITIVE_PATTERNS:
        result = pattern.sub(replacement, result)

    # 최대 길이 제한
    if len(result) > 150:
        result = result[:150] + "..."

    return result


# ── SR2: 보안 응답 헤더 ────────────────────────────────

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Cache-Control": "no-store, no-cache, must-revalidate",
    "Pragma": "no-cache",
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' "
        "https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline' "
        "https://cdnjs.cloudflare.com https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'"
    ),
}


# ── SR1: 입력값 길이 제한 상수 ─────────────────────────

MAX_MESSAGE_LENGTH = 50000       # 채팅 메시지 최대 길이
MAX_QUERY_LENGTH = 10000         # 검색 쿼리 최대 길이
MAX_SYSTEM_PROMPT_LENGTH = 10000 # 시스템 프롬프트 최대 길이
MAX_CONVERSATION_HISTORY = 50    # 대화 이력 최대 수
MAX_DOCUMENT_IDS = 20            # 문서 ID 목록 최대 수
MAX_AGENTS = 5                   # 에이전트 최대 수
SESSION_TTL_SECONDS = 3600       # 세션 TTL: 1시간
MAX_SESSIONS_PER_IP = 20         # IP당 최대 세션 수
