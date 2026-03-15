"""DeepDive - Agentic RAG 기반 문서 분석 서비스 (메인 앱)

AI Provider 지원: FabriX / Claude API / AWS Bedrock
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .config import get_settings, AIProvider
from .models.schemas import HealthResponse
from sqlalchemy import text
from .routers import documents, chat, analysis, reports
from .routers import translation, fabrix_direct
from .routers import notebook, search, usage
from .middleware import RequestLoggingMiddleware, SecurityHeadersMiddleware, fabrix_error_handler
from .services.ai_provider import get_ai_provider, reset_ai_provider
from .security import check_rate_limit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작/종료 시 리소스 관리

    초기화 순서:
    1. 디렉토리 생성
    2. PostgreSQL 테이블 생성
    3. Elasticsearch 인덱스 생성
    4. Milvus 컬렉션 생성
    5. AI Provider 초기화
    """
    settings = get_settings()
    logger.info(f"DeepDive 서비스를 시작합니다... [AI Provider: {settings.ai_provider.value}]")
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(os.path.join(settings.upload_dir, "reports"), exist_ok=True)

    # 1. PostgreSQL 초기화
    try:
        from .services.database import init_db
        await init_db()
        logger.info("PostgreSQL 초기화 완료")
    except Exception as e:
        logger.error(f"PostgreSQL 초기화 실패: {e}")
        logger.warning("PostgreSQL 없이 서비스 시작 — 일부 기능 제한")

    # 2. Elasticsearch 초기화
    try:
        from .services.elastic_service import get_elastic_service
        es = get_elastic_service()
        await es.init_index()
        logger.info("Elasticsearch 초기화 완료")
    except Exception as e:
        logger.warning(f"Elasticsearch 초기화 실패: {e} — 텍스트 검색 비활성화")

    # 3. Milvus 초기화
    try:
        from .services.vector_store import get_vector_store
        vs = get_vector_store()
        await vs.connect()
        logger.info("Milvus 초기화 완료")
    except Exception as e:
        logger.warning(f"Milvus 초기화 실패: {e} — 벡터 검색 비활성화")

    # 4. AI Provider 초기화
    get_ai_provider()

    yield

    # ── 종료 정리 ──
    # AI Provider
    provider = get_ai_provider()
    await provider.close()

    # Elasticsearch
    try:
        from .services.elastic_service import get_elastic_service
        es = get_elastic_service()
        await es.close()
    except Exception:
        pass

    # Milvus
    try:
        from .services.vector_store import get_vector_store
        vs = get_vector_store()
        await vs.close()
    except Exception:
        pass

    # PostgreSQL
    try:
        from .services.database import close_db
        await close_db()
    except Exception:
        pass

    logger.info("DeepDive 서비스를 종료합니다.")


app = FastAPI(
    title="DeepDive",
    description=(
        "Agentic RAG 기반 문서 분석 서비스\n\n"
        "## AI Provider 지원\n"
        "- **FabriX**: Samsung 내부 AI 플랫폼 (RAG, Agent, Security Filter 포함)\n"
        "- **Claude API**: Anthropic Claude 직접 호출 (anthropic SDK)\n"
        "- **Bedrock**: AWS Bedrock 경유 Claude 호출 (boto3)\n\n"
        "## 주요 기능\n"
        "- **문서 관리**: 업로드, 임베딩, 상태 관리\n"
        "- **RAG 채팅**: Knowledge/임베딩 기반 질의응답\n"
        "- **멀티에이전트 분석**: 병렬 에이전트 분석 및 결과 종합\n"
        "- **리포트 생성**: HTML/PPTX/Markdown/Text\n"
        "- **번역/요약**: 파일 기반 번역 및 요약\n"
        "- **FabriX 직접 호출**: Agent/LLM/보안필터\n"
        "- **SSE 스트리밍**: 실시간 토큰 단위 응답\n"
        "- **대화 세션**: 멀티턴 대화 기록 유지\n\n"
        "## v2.0 신규 기능\n"
        "- **Notebook Guide**: NotebookLM 스타일 FAQ/학습가이드/타임라인/브리핑 자동 생성\n"
        "- **Web Search RAG**: Perplexity 스타일 웹검색+문서 융합 답변\n"
        "- **인라인 인용**: 소스 근거 기반 응답 (인용번호, 관련성 점수)\n"
        "- **후속 질문 추천**: 대화 맥락 기반 Follow-up 질문 자동 생성\n"
        "- **Focus Mode**: 학술/기술/경영진/창의적 분석 모드\n"
        "- **PostgreSQL 영속성**: 대화/문서/사용량 영구 저장\n"
        "- **Elasticsearch**: BM25 풀텍스트 검색 + 한국어 nori\n"
        "- **Milvus**: 벡터 시맨틱 검색 (Hybrid Search)\n"
        "- **사용량 대시보드**: 토큰/비용/프로바이더별 통계"
    ),
    version="3.0.0",
    lifespan=lifespan,
)

# ── 미들웨어 ──────────────────────────────
settings = get_settings()

# SR2: CORS - 와일드카드 제거, 명시적 출처만 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-API-Key", "X-Request-Id"],
)
app.add_middleware(SecurityHeadersMiddleware)  # SR2: 보안 헤더
app.add_middleware(RequestLoggingMiddleware)

# 글로벌 예외 핸들러
app.add_exception_handler(Exception, fabrix_error_handler)

# ── API 라우터 등록 ───────────────────────
app.include_router(documents.router)     # 문서 관리
app.include_router(chat.router)          # 채팅 (일반, RAG, 스트리밍, 세션)
app.include_router(analysis.router)      # 분석 (단일, 멀티에이전트, 자동)
app.include_router(reports.router)       # 리포트 (HTML, PPTX, MD, TXT)
app.include_router(translation.router)   # 번역/요약
app.include_router(fabrix_direct.router) # FabriX 직접호출 (보안필터, Agent, LLM)
app.include_router(notebook.router)     # Notebook Guide (FAQ, Study Guide, Timeline 등)
app.include_router(search.router)       # Web Search 통합 RAG (인용 포함)
app.include_router(usage.router)        # 사용량 대시보드

# ── 프론트엔드 서빙 ──────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "..", "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="frontend")


@app.get("/", tags=["Root"])
async def root():
    """프론트엔드 페이지 또는 API 소개"""
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {
        "service": "DeepDive",
        "description": "Agentic RAG 기반 문서 분석 서비스",
        "docs_url": "/docs",
        "version": "3.0.0",
    }


# ── Provider 상태 & 전환 API ─────────────

@app.get("/api/provider", tags=["Provider"])
async def get_provider_info():
    """현재 활성 AI Provider 정보 조회 (SR4: 내부 URL 비노출)"""
    settings = get_settings()
    provider = get_ai_provider()

    info = {
        "active_provider": settings.ai_provider.value,
        "provider_class": provider.provider_name,
        "available_providers": [p.value for p in AIProvider],
    }

    # SR4: 자격증명 상세 대신 설정 여부만 반환
    if settings.ai_provider == AIProvider.CLAUDE:
        info["model"] = settings.claude_model
        info["configured"] = bool(settings.anthropic_api_key)
    elif settings.ai_provider == AIProvider.BEDROCK:
        info["model"] = settings.bedrock_model_id
        info["region"] = settings.aws_region
        info["configured"] = True
    elif settings.ai_provider == AIProvider.FABRIX:
        info["configured"] = bool(settings.fabrix_client_token)

    return info


@app.post("/api/provider/switch", tags=["Provider"])
async def switch_provider(provider_name: str, request: Request):
    """런타임 AI Provider 전환

    주의: 이 API는 환경변수를 변경하지 않고 인메모리에서만 전환합니다.
    영구적 변경은 .env 파일의 AI_PROVIDER 값을 수정하세요.
    """
    await check_rate_limit(request, "provider_switch")
    try:
        target = AIProvider(provider_name.lower())
    except ValueError:
        return {
            "error": f"지원하지 않는 Provider: {provider_name}",
            "available": [p.value for p in AIProvider],
        }

    # 현재 Provider 정리
    current = get_ai_provider()
    await current.close()

    # Settings 갱신 (lru_cache 초기화)
    from .config import get_settings as _gs
    _gs.cache_clear()

    # 환경변수를 임시 설정
    os.environ["AI_PROVIDER"] = target.value

    # Provider 리셋
    reset_ai_provider()
    new_provider = get_ai_provider()

    logger.info(f"AI Provider 전환: → {target.value}")

    return {
        "message": f"Provider가 {target.value}로 전환되었습니다.",
        "active_provider": target.value,
        "provider_class": new_provider.provider_name,
    }


# ── Health & Models ──────────────────────

@app.get("/api/health", tags=["Health"])
async def health_check():
    """서비스 상태 확인"""
    settings = get_settings()
    provider = get_ai_provider()
    connected = False
    models = []

    if settings.ai_provider == AIProvider.FABRIX:
        from .services.fabrix_client import get_fabrix_client
        fabrix = get_fabrix_client()
        try:
            result = await fabrix.get_models()
            connected = True
            if isinstance(result, list):
                models = [m.get("modelId", "unknown") for m in result[:5]]
        except Exception as e:
            logger.warning(f"FabriX 연결 확인 실패: {e}")
    elif settings.ai_provider == AIProvider.CLAUDE:
        try:
            # 간단한 연결 테스트
            result = await provider.chat(contents=["ping"], llm_config={"max_new_tokens": 5})
            connected = True
            models = [settings.claude_model]
        except Exception as e:
            logger.warning(f"Claude API 연결 확인 실패: {e}")
    elif settings.ai_provider == AIProvider.BEDROCK:
        try:
            result = await provider.chat(contents=["ping"], llm_config={"max_new_tokens": 5})
            connected = True
            models = [settings.bedrock_model_id]
        except Exception as e:
            logger.warning(f"Bedrock 연결 확인 실패: {e}")

    # 인프라 상태 확인
    infra_status = {}
    try:
        from .services.elastic_service import get_elastic_service
        es = get_elastic_service()
        infra_status["elasticsearch"] = await es.health_check()
    except Exception:
        infra_status["elasticsearch"] = False

    try:
        from .services.vector_store import get_vector_store
        vs = get_vector_store()
        infra_status["milvus"] = await vs.health_check()
    except Exception:
        infra_status["milvus"] = False

    try:
        from .services.database import get_db
        async with get_db() as db:
            await db.execute(text("SELECT 1"))
        infra_status["postgresql"] = True
    except Exception:
        infra_status["postgresql"] = False

    return {
        "status": "healthy",
        "version": "3.0.0",
        "ai_connected": connected,
        "provider": settings.ai_provider.value,
        "available_models": models,
        "infrastructure": infra_status,
    }


@app.get("/api/models", tags=["Models"])
async def list_models():
    """사용 가능한 모든 모델 목록 조회"""
    settings = get_settings()
    result = {
        "provider": settings.ai_provider.value,
        "chat_models": [],
        "rag_models": [],
        "all_models": [],
        "llm_models": [],
        "translation_models": [],
    }

    if settings.ai_provider == AIProvider.FABRIX:
        from .services.fabrix_client import get_fabrix_client
        fabrix = get_fabrix_client()
        for key, fn in [
            ("chat_models", fabrix.get_models),
            ("rag_models", fabrix.get_rag_models),
            ("all_models", fabrix.get_all_models),
            ("llm_models", fabrix.get_llm_models),
            ("translation_models", fabrix.get_translation_models),
        ]:
            try:
                result[key] = await fn()
            except Exception:
                pass
    elif settings.ai_provider == AIProvider.CLAUDE:
        result["chat_models"] = [{"modelId": settings.claude_model, "provider": "anthropic"}]
    elif settings.ai_provider == AIProvider.BEDROCK:
        result["chat_models"] = [{"modelId": settings.bedrock_model_id, "provider": "bedrock"}]

    return result


@app.get("/api/knowledges", tags=["Knowledge"])
async def list_knowledges(
    keyword: str = "",
    page: int = 1,
    limit: int = 10,
):
    """사용 가능한 Knowledge 목록 조회 (FabriX 전용)"""
    # SR1: 입력 범위 검증
    from fastapi import Query
    if len(keyword) > 100:
        keyword = keyword[:100]
    page = max(1, min(page, 1000))
    limit = max(1, min(limit, 100))

    settings = get_settings()
    if settings.ai_provider != AIProvider.FABRIX:
        return {"items": [], "message": "Knowledge 기능은 FabriX Provider에서만 지원됩니다."}

    from .services.fabrix_client import get_fabrix_client
    fabrix = get_fabrix_client()
    try:
        return await fabrix.get_knowledges(keyword=keyword, page=page, limit=limit)
    except Exception:
        # SR4: 에러 상세 비노출
        return {"items": [], "message": "Knowledge 목록 조회에 실패했습니다."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
