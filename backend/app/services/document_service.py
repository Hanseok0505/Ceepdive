"""문서 관리 서비스 - PostgreSQL + Elasticsearch + Milvus 통합

파이프라인:
1. 파일 업로드 → 로컬 저장 + PostgreSQL 메타데이터
2. 텍스트 추출 → Elasticsearch 인덱싱 (BM25 검색용)
3. 임베딩 생성 → Milvus 저장 (시맨틱 검색용)
"""

import os
import uuid
import asyncio
import logging
from typing import Optional
from datetime import datetime

from ..config import get_settings
from ..models.schemas import DocumentInfo, DocumentStatus

logger = logging.getLogger(__name__)


class DocumentService:
    """문서 업로드, 인덱싱, 상태 관리를 담당하는 서비스

    PostgreSQL: 메타데이터 영속성
    Elasticsearch: 풀텍스트 검색 (BM25)
    Milvus: 시맨틱 벡터 검색
    """

    def __init__(self):
        self.settings = get_settings()
        os.makedirs(self.settings.upload_dir, exist_ok=True)

    # ── 업로드 ────────────────────────────

    async def upload_document(
        self, file_content: bytes, filename: str, tags: Optional[list[str]] = None,
    ) -> DocumentInfo:
        """문서 업로드 → PostgreSQL 저장 → 비동기 인덱싱"""
        doc_id = str(uuid.uuid4())

        # 1. 로컬 파일 저장
        file_path = os.path.join(self.settings.upload_dir, f"{doc_id}_{filename}")
        with open(file_path, "wb") as f:
            f.write(file_content)

        # 2. 텍스트 추출
        text_content = self._extract_text(file_content, filename)

        # 3. PostgreSQL 메타데이터 저장
        doc_info = await self._save_to_db(
            doc_id, filename, len(file_content), text_content, tags or []
        )

        # 4. 비동기 인덱싱 (ES + Milvus)
        asyncio.create_task(
            self._index_document(doc_id, filename, text_content, len(file_content), tags)
        )

        return doc_info

    async def _save_to_db(
        self, doc_id: str, filename: str, file_size: int,
        text_content: str, tags: list[str],
    ) -> DocumentInfo:
        """PostgreSQL에 문서 메타데이터 저장"""
        try:
            from .database import get_db, Document as DBDocument
            async with get_db() as db:
                doc = DBDocument(
                    id=doc_id,
                    filename=filename,
                    file_size=file_size,
                    status="uploaded",
                    text_content=text_content[:100000],  # 100K 제한
                    tags=tags,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                )
                db.add(doc)
                await db.flush()

            return DocumentInfo(
                id=doc_id,
                filename=filename,
                file_size=file_size,
                status=DocumentStatus.UPLOADED,
            )
        except Exception as e:
            logger.error(f"DB 저장 실패: {e}")
            # DB 실패해도 DocumentInfo는 반환
            return DocumentInfo(
                id=doc_id,
                filename=filename,
                file_size=file_size,
                status=DocumentStatus.ERROR,
            )

    async def _index_document(
        self, doc_id: str, filename: str, text_content: str,
        file_size: int, tags: Optional[list[str]],
    ):
        """Elasticsearch + Milvus 비동기 인덱싱"""
        if not text_content.strip():
            await self._update_status(doc_id, "ready")
            return

        await self._update_status(doc_id, "embedding")

        # Elasticsearch 인덱싱
        es_ok = await self._index_elasticsearch(doc_id, filename, text_content, file_size, tags)

        # Milvus 임베딩 (실패해도 ES만으로 동작 가능)
        milvus_ok = await self._index_milvus(doc_id, text_content)

        status = "ready" if es_ok else "error"
        await self._update_status(doc_id, status)
        logger.info(f"문서 인덱싱 완료: {doc_id} (ES={es_ok}, Milvus={milvus_ok})")

    async def _index_elasticsearch(
        self, doc_id: str, filename: str, text_content: str,
        file_size: int, tags: Optional[list[str]],
    ) -> bool:
        """Elasticsearch에 문서 청크 인덱싱"""
        try:
            from .elastic_service import get_elastic_service
            es = get_elastic_service()
            await es.index_document(
                doc_id=doc_id,
                filename=filename,
                content=text_content,
                file_size=file_size,
                tags=tags,
            )
            return True
        except Exception as e:
            logger.error(f"ES 인덱싱 실패 ({doc_id}): {e}")
            return False

    async def _index_milvus(self, doc_id: str, text_content: str) -> bool:
        """Milvus에 임베딩 벡터 저장"""
        try:
            from .vector_store import get_vector_store, get_embedding_provider
            from .elastic_service import split_text_chunks

            # 청크 분할 (ES와 동일한 크기)
            chunks = split_text_chunks(text_content)
            if not chunks:
                return True

            # 임베딩 생성
            embedding_provider = get_embedding_provider()
            embeddings = await embedding_provider.embed_texts(chunks)
            if not embeddings:
                logger.warning(f"임베딩 생성 실패 — Milvus 건너뜀 ({doc_id})")
                return False

            # Milvus 저장
            vector_store = get_vector_store()
            count = await vector_store.insert_embeddings(doc_id, chunks, embeddings)
            return count > 0
        except Exception as e:
            logger.error(f"Milvus 인덱싱 실패 ({doc_id}): {e}")
            return False

    async def _update_status(self, doc_id: str, status: str):
        """PostgreSQL 문서 상태 업데이트"""
        try:
            from .database import get_db, Document as DBDocument
            from sqlalchemy import update
            async with get_db() as db:
                await db.execute(
                    update(DBDocument)
                    .where(DBDocument.id == doc_id)
                    .values(status=status, updated_at=datetime.utcnow())
                )
        except Exception as e:
            logger.warning(f"상태 업데이트 실패 ({doc_id}): {e}")

    # ── 조회 ────────────────────────────

    async def get_document(self, doc_id: str) -> Optional[DocumentInfo]:
        """문서 메타데이터 조회 (PostgreSQL)"""
        try:
            from .database import get_db, Document as DBDocument
            async with get_db() as db:
                result = await db.get(DBDocument, doc_id)
                if result:
                    return DocumentInfo(
                        id=result.id,
                        filename=result.filename,
                        file_size=result.file_size,
                        status=DocumentStatus(result.status),
                    )
            return None
        except Exception as e:
            logger.error(f"문서 조회 실패: {e}")
            return None

    async def get_all_documents(self) -> list[DocumentInfo]:
        """전체 문서 목록 조회 (PostgreSQL)"""
        try:
            from .database import get_db, Document as DBDocument
            from sqlalchemy import select
            async with get_db() as db:
                result = await db.execute(
                    select(DBDocument).order_by(DBDocument.created_at.desc())
                )
                rows = result.scalars().all()
                return [
                    DocumentInfo(
                        id=row.id,
                        filename=row.filename,
                        file_size=row.file_size,
                        status=DocumentStatus(row.status),
                    )
                    for row in rows
                ]
        except Exception as e:
            logger.error(f"문서 목록 조회 실패: {e}")
            return []

    async def get_document_text(self, doc_id: str) -> str:
        """문서의 텍스트 내용 조회 (PostgreSQL text_content)"""
        try:
            from .database import get_db, Document as DBDocument
            async with get_db() as db:
                result = await db.get(DBDocument, doc_id)
                return result.text_content if result else ""
        except Exception as e:
            logger.error(f"텍스트 조회 실패: {e}")
            return ""

    def get_document_content(self, doc_id: str) -> Optional[bytes]:
        """문서 원본 파일 읽기 (로컬 파일 시스템)"""
        # doc_id로 시작하는 파일 찾기
        upload_dir = self.settings.upload_dir
        try:
            for fname in os.listdir(upload_dir):
                if fname.startswith(doc_id):
                    fpath = os.path.join(upload_dir, fname)
                    with open(fpath, "rb") as f:
                        return f.read()
        except Exception as e:
            logger.error(f"파일 읽기 실패: {e}")
        return None

    # ── 삭제 ────────────────────────────

    async def delete_document(self, doc_id: str) -> bool:
        """문서 삭제 (DB + ES + Milvus + 로컬 파일)"""
        deleted = False

        # PostgreSQL 삭제
        try:
            from .database import get_db, Document as DBDocument
            from sqlalchemy import delete
            async with get_db() as db:
                result = await db.execute(
                    delete(DBDocument).where(DBDocument.id == doc_id)
                )
                deleted = result.rowcount > 0
        except Exception as e:
            logger.warning(f"DB 삭제 실패: {e}")

        # Elasticsearch 삭제
        try:
            from .elastic_service import get_elastic_service
            es = get_elastic_service()
            await es.delete_document(doc_id)
        except Exception as e:
            logger.warning(f"ES 삭제 실패: {e}")

        # Milvus 삭제
        try:
            from .vector_store import get_vector_store
            vs = get_vector_store()
            await vs.delete_document(doc_id)
        except Exception as e:
            logger.warning(f"Milvus 삭제 실패: {e}")

        # 로컬 파일 삭제
        try:
            upload_dir = self.settings.upload_dir
            for fname in os.listdir(upload_dir):
                if fname.startswith(doc_id):
                    os.remove(os.path.join(upload_dir, fname))
                    deleted = True
        except Exception as e:
            logger.warning(f"파일 삭제 실패: {e}")

        return deleted

    # ── 텍스트 추출 ────────────────────────

    def _extract_text(self, content: bytes, filename: str) -> str:
        """파일에서 텍스트 추출"""
        ext = os.path.splitext(filename)[1].lower()

        if ext in (".txt", ".md", ".csv", ".json", ".xml", ".html", ".py", ".js", ".ts"):
            try:
                return content.decode("utf-8", errors="replace")
            except Exception:
                return ""

        if ext == ".pdf":
            return self._extract_pdf_text(content)

        if ext in (".docx",):
            return self._extract_docx_text(content)

        if ext in (".pptx",):
            return self._extract_pptx_text(content)

        # 바이너리 파일은 빈 텍스트
        try:
            return content.decode("utf-8", errors="replace")
        except Exception:
            return ""

    def _extract_pdf_text(self, content: bytes) -> str:
        """PDF 텍스트 추출"""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=content, filetype="pdf")
            texts = []
            for page in doc:
                texts.append(page.get_text())
            doc.close()
            return "\n\n".join(texts)
        except ImportError:
            logger.warning("PyMuPDF 미설치 — PDF 텍스트 추출 불가")
            return "[PDF 파일 — 텍스트 추출 라이브러리 필요]"
        except Exception as e:
            logger.error(f"PDF 텍스트 추출 실패: {e}")
            return ""

    def _extract_docx_text(self, content: bytes) -> str:
        """DOCX 텍스트 추출"""
        try:
            import io
            from docx import Document as DocxDocument
            doc = DocxDocument(io.BytesIO(content))
            texts = [para.text for para in doc.paragraphs if para.text.strip()]
            return "\n\n".join(texts)
        except ImportError:
            logger.warning("python-docx 미설치 — DOCX 텍스트 추출 불가")
            return "[DOCX 파일 — 텍스트 추출 라이브러리 필요]"
        except Exception as e:
            logger.error(f"DOCX 텍스트 추출 실패: {e}")
            return ""

    def _extract_pptx_text(self, content: bytes) -> str:
        """PPTX 텍스트 추출"""
        try:
            import io
            from pptx import Presentation
            prs = Presentation(io.BytesIO(content))
            texts = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for para in shape.text_frame.paragraphs:
                            if para.text.strip():
                                texts.append(para.text)
            return "\n\n".join(texts)
        except ImportError:
            logger.warning("python-pptx 미설치 — PPTX 텍스트 추출 불가")
            return "[PPTX 파일 — 텍스트 추출 라이브러리 필요]"
        except Exception as e:
            logger.error(f"PPTX 텍스트 추출 실패: {e}")
            return ""


# 싱글톤
_document_service: Optional[DocumentService] = None


def get_document_service() -> DocumentService:
    global _document_service
    if _document_service is None:
        _document_service = DocumentService()
    return _document_service
