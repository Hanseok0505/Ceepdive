"""번역/요약 라우터 - 파일 기반 번역 및 요약

KISA 적용:
- SR1: 입력 검증 (파일명 살균, style 패턴, file_uuid 검증)
- SR2: Rate Limiting
- SR4: 에러 메시지 살균
"""

import io
import re
from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from ..services.translation_service import get_translation_service
from ..security import (
    check_rate_limit,
    sanitize_error_message,
    sanitize_filename,
    validate_file_extension,
)

router = APIRouter(prefix="/api/translation", tags=["Translation & Summary"])

# SR1: file_uuid 형식 검증
_FILE_UUID_RE = re.compile(r"^[a-f0-9\-]{1,100}$")

# SR1: 허용 스타일 화이트리스트
_SUMMARY_STYLES = {
    "paragraph-basic", "paragraph-in-detail", "paragraph-within-3lines",
    "bullet-form-basic", "bullet-in-detail", "bullet-within-3lines",
}
_TRANSLATE_STYLES = {"basic", "politly", "friendly"}


@router.get("/models")
async def list_translation_models(request: Request):
    """번역/요약에 사용 가능한 모델 목록 조회"""
    await check_rate_limit(request, "default")
    service = get_translation_service()
    try:
        return await service.get_models()
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/summarize")
async def summarize_file(
    request: Request,
    file: UploadFile = File(...),
    style: str = Query(
        "paragraph-basic",
        description="요약 스타일: paragraph-basic, paragraph-in-detail, "
        "paragraph-within-3lines, bullet-form-basic, "
        "bullet-in-detail, bullet-within-3lines",
    ),
    model_id: str = Query(None, description="사용할 모델 ID"),
):
    """파일 내용을 요약 - 다양한 스타일 지원"""
    await check_rate_limit(request, "chat")

    if not file.filename:
        raise HTTPException(status_code=400, detail="파일명이 필요합니다.")

    # SR1: 파일명 살균 및 확장자 검증
    safe_filename = sanitize_filename(file.filename)
    try:
        validate_file_extension(safe_filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # SR1: 스타일 화이트리스트 검증
    if style not in _SUMMARY_STYLES:
        raise HTTPException(status_code=400, detail=f"허용되지 않은 요약 스타일입니다.")

    # SR1: model_id 검증
    if model_id and len(model_id) > 200:
        raise HTTPException(status_code=400, detail="model_id가 너무 깁니다.")

    content = await file.read()

    # SR1: 파일 크기 검증
    from ..config import get_settings
    settings = get_settings()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size or len(content) == 0:
        raise HTTPException(status_code=400, detail="파일 크기가 잘못되었습니다.")

    service = get_translation_service()
    try:
        result = await service.summarize_file(
            file_content=content,
            filename=safe_filename,
            style=style,
            model_id=model_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.post("/translate")
async def translate_file(
    request: Request,
    file: UploadFile = File(...),
    style: str = Query(
        "basic",
        description="번역 스타일: basic, politly, friendly",
    ),
    model_id: str = Query(None, description="사용할 모델 ID"),
):
    """파일 내용을 번역"""
    await check_rate_limit(request, "chat")

    if not file.filename:
        raise HTTPException(status_code=400, detail="파일명이 필요합니다.")

    # SR1: 파일명 살균 및 확장자 검증
    safe_filename = sanitize_filename(file.filename)
    try:
        validate_file_extension(safe_filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # SR1: 스타일 화이트리스트 검증
    if style not in _TRANSLATE_STYLES:
        raise HTTPException(status_code=400, detail=f"허용되지 않은 번역 스타일입니다.")

    if model_id and len(model_id) > 200:
        raise HTTPException(status_code=400, detail="model_id가 너무 깁니다.")

    content = await file.read()

    from ..config import get_settings
    settings = get_settings()
    max_size = settings.max_upload_size_mb * 1024 * 1024
    if len(content) > max_size or len(content) == 0:
        raise HTTPException(status_code=400, detail="파일 크기가 잘못되었습니다.")

    service = get_translation_service()
    try:
        result = await service.translate_file(
            file_content=content,
            filename=safe_filename,
            style=style,
            model_id=model_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))


@router.get("/download")
async def download_translation(request: Request, file_uuid: str = Query(...)):
    """번역 결과 파일 다운로드 (doc 형식)"""
    await check_rate_limit(request, "default")

    # SR1: file_uuid 형식 검증
    if not _FILE_UUID_RE.match(file_uuid):
        raise HTTPException(status_code=400, detail="잘못된 file_uuid 형식입니다.")

    service = get_translation_service()
    try:
        file_bytes = await service.download_translation_file(file_uuid)
        return StreamingResponse(
            io.BytesIO(file_bytes),
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": f"attachment; filename=translation_{file_uuid[:8]}.doc"},
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(e)))
