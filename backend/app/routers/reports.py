"""리포트 라우터 - 경로 조작 방지 적용 (SR1)"""

import os
import re
from typing import Optional
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from ..models.schemas import ReportRequest, ReportResponse, ReportFormat
from ..services.report_generator import get_report_generator
from ..security import validate_path_traversal, check_rate_limit

router = APIRouter(prefix="/api/reports", tags=["Reports"])

# SR1: 리포트 파일명 화이트리스트 패턴 (UUID + 확장자만 허용)
_SAFE_REPORT_FILENAME = re.compile(r"^report_[a-f0-9]{8}\.(html|pptx|md|txt)$")


@router.post("/generate", response_model=ReportResponse)
async def generate_report(req: ReportRequest, request: Request):
    """분석 결과를 기반으로 리포트 생성"""
    await check_rate_limit(request, "report")

    generator = get_report_generator()
    try:
        return await generator.generate(
            title=req.title,
            analysis_results=req.analysis_results,
            report_format=req.format,
            language=req.language,
            template=req.template,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail="리포트 생성에 실패했습니다.")


@router.get("/download/{filename}")
async def download_report(filename: str):
    """생성된 리포트 파일 다운로드 (SR1: 경로 조작 방지)"""
    generator = get_report_generator()

    # SR1: 파일명 화이트리스트 검증
    if not _SAFE_REPORT_FILENAME.match(filename):
        raise HTTPException(
            status_code=400,
            detail="잘못된 파일명 형식입니다.",
        )

    file_path = os.path.join(generator.output_dir, filename)

    # SR1: 경로 조작 공격 방지 (Path Traversal)
    try:
        validated_path = validate_path_traversal(generator.output_dir, file_path)
    except ValueError:
        raise HTTPException(status_code=400, detail="잘못된 파일 경로입니다.")

    if not os.path.exists(validated_path):
        raise HTTPException(status_code=404, detail="리포트 파일을 찾을 수 없습니다.")

    media_types = {
        ".html": "text/html",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".md": "text/markdown",
        ".txt": "text/plain",
    }
    ext = os.path.splitext(filename)[1].lower()
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        path=validated_path,
        filename=filename,
        media_type=media_type,
    )


class EnhanceRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=50000)
    instruction: Optional[str] = Field(None, max_length=5000)


@router.post("/enhance")
async def enhance_report(req: EnhanceRequest, request: Request):
    """AI를 활용하여 리포트 내용 보강"""
    await check_rate_limit(request, "report")

    generator = get_report_generator()
    try:
        enhanced = await generator.enhance_with_ai(
            content=req.content,
            instruction=req.instruction or "이 내용을 더 전문적이고 읽기 좋게 다듬어주세요.",
        )
        return {"content": enhanced}
    except Exception as e:
        raise HTTPException(status_code=500, detail="리포트 보강에 실패했습니다.")
