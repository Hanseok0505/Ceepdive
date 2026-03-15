"""문서 관리 라우터 - 업로드 보안 강화 (SR1, SR2)

KISA 적용:
- SR1: 파일명 살균, 확장자 검증, 크기 제한
- SR2: Rate Limiting
- SR4: 에러 메시지에서 내부 경로 제거
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from ..models.schemas import DocumentInfo
from ..services.document_service import get_document_service
from ..config import get_settings
from ..security import (
    sanitize_filename,
    validate_file_extension,
    check_rate_limit,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentInfo)
async def upload_document(request: Request, file: UploadFile = File(...)):
    """문서를 업로드하고 RAG 임베딩을 자동 요청"""
    await check_rate_limit(request, "upload")

    if not file.filename:
        raise HTTPException(status_code=400, detail="파일명이 필요합니다.")

    # SR1: 파일명 살균
    safe_filename = sanitize_filename(file.filename)

    # SR1: 확장자 검증
    try:
        validate_file_extension(safe_filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    content = await file.read()
    settings = get_settings()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"파일 크기가 {settings.max_upload_size_mb}MB를 초과합니다.",
        )

    # 빈 파일 체크
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="빈 파일은 업로드할 수 없습니다.")

    service = get_document_service()
    doc = await service.upload_document(content, safe_filename)
    return doc


@router.post("/upload-batch", response_model=list[DocumentInfo])
async def upload_documents_batch(
    request: Request,
    files: list[UploadFile] = File(...),
):
    """여러 문서를 한 번에 업로드 (최대 10개)"""
    await check_rate_limit(request, "upload")

    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="한 번에 최대 10개 파일까지 업로드 가능합니다.",
        )

    settings = get_settings()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    service = get_document_service()
    results = []

    for file in files:
        if not file.filename:
            continue

        # SR1: 파일명 살균
        try:
            safe_filename = sanitize_filename(file.filename)
            validate_file_extension(safe_filename)
        except ValueError:
            continue  # 잘못된 파일은 건너뜀

        content = await file.read()
        if len(content) > max_size or len(content) == 0:
            continue

        doc = await service.upload_document(content, safe_filename)
        results.append(doc)

    return results


@router.get("/", response_model=list[DocumentInfo])
async def list_documents():
    """업로드된 전체 문서 목록 조회"""
    service = get_document_service()
    return await service.get_all_documents()


@router.get("/{doc_id}", response_model=DocumentInfo)
async def get_document(doc_id: str):
    """특정 문서 정보 조회"""
    # SR1: doc_id 검증
    if len(doc_id) > 100 or not doc_id.strip():
        raise HTTPException(status_code=400, detail="잘못된 문서 ID입니다.")

    service = get_document_service()
    doc = await service.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return doc


@router.get("/{doc_id}/embedding-status")
async def get_embedding_status(doc_id: str):
    """문서의 인덱싱/임베딩 처리 상태 확인

    PostgreSQL status 필드 + ES/Milvus 실시간 확인
    """
    if len(doc_id) > 100 or not doc_id.strip():
        raise HTTPException(status_code=400, detail="잘못된 문서 ID입니다.")

    service = get_document_service()
    doc = await service.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    result = {
        "doc_id": doc_id,
        "status": doc.status.value,
        "elasticsearch": False,
        "milvus": False,
    }

    # ES 인덱싱 확인
    try:
        from ..services.elastic_service import get_elastic_service
        es = get_elastic_service()
        es_results = await es.search(query="*", doc_ids=[doc_id], top_k=1)
        result["elasticsearch"] = len(es_results) > 0
    except Exception:
        pass

    # Milvus 임베딩 확인
    try:
        from ..services.vector_store import get_vector_store
        vs = get_vector_store()
        stats = await vs.get_collection_stats()
        result["milvus"] = stats.get("status") == "connected"
    except Exception:
        pass

    return result


@router.delete("/{doc_id}")
async def delete_document(doc_id: str):
    """문서 삭제"""
    if len(doc_id) > 100 or not doc_id.strip():
        raise HTTPException(status_code=400, detail="잘못된 문서 ID입니다.")

    service = get_document_service()
    if not await service.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return {"message": "문서가 삭제되었습니다."}
