"""PostgreSQL 영속성 레이어

기존 SQLite 기반에서 PostgreSQL (database.py) 기반으로 전환.
기존 API 호환성 유지하면서 내부적으로 SQLAlchemy async ORM 사용.

DB 미연결 시 graceful degradation — 읽기 메서드는 빈 결과,
쓰기 메서드는 조용히 실패하여 서비스 가용성 유지.
"""

import logging
from datetime import datetime, timedelta
from typing import Optional
from ..config import get_settings

logger = logging.getLogger(__name__)


def _db_unavailable(method_name: str):
    """DB 연결 실패 시 경고 로그"""
    logger.warning(f"PostgreSQL 미연결 — {method_name} 건너뜀")


class PersistenceService:
    """PostgreSQL 기반 데이터 영속성 (database.py 래퍼)"""

    def __init__(self):
        self.settings = get_settings()

    # ── 대화 관리 ────────────────────

    async def create_conversation(
        self, conv_id: str, title: str = "", focus_mode: str = "balanced"
    ) -> dict:
        now = datetime.utcnow()
        try:
            from .database import get_db, Conversation
            async with get_db() as db:
                conv = Conversation(
                    id=conv_id, title=title, focus_mode=focus_mode,
                    created_at=now, updated_at=now,
                )
                db.add(conv)
        except Exception as e:
            _db_unavailable(f"create_conversation: {e}")
        return {"id": conv_id, "title": title, "focus_mode": focus_mode, "created_at": now.isoformat()}

    async def get_conversation(self, conv_id: str) -> Optional[dict]:
        try:
            from .database import get_db, Conversation
            async with get_db() as db:
                row = await db.get(Conversation, conv_id)
                if row:
                    return {
                        "id": row.id, "title": row.title, "focus_mode": row.focus_mode,
                        "created_at": row.created_at.isoformat(), "updated_at": row.updated_at.isoformat(),
                    }
        except Exception as e:
            _db_unavailable(f"get_conversation: {e}")
        return None

    async def list_conversations(self, limit: int = 50, offset: int = 0) -> list[dict]:
        try:
            from .database import get_db, Conversation
            from sqlalchemy import select
            async with get_db() as db:
                stmt = (
                    select(Conversation)
                    .order_by(Conversation.updated_at.desc())
                    .limit(limit).offset(offset)
                )
                result = await db.execute(stmt)
                rows = result.scalars().all()
                return [
                    {
                        "id": r.id, "title": r.title, "focus_mode": r.focus_mode,
                        "created_at": r.created_at.isoformat(),
                        "updated_at": r.updated_at.isoformat(),
                    }
                    for r in rows
                ]
        except Exception as e:
            _db_unavailable(f"list_conversations: {e}")
            return []

    async def delete_conversation(self, conv_id: str) -> bool:
        try:
            from .database import get_db, Conversation
            from sqlalchemy import delete
            async with get_db() as db:
                result = await db.execute(
                    delete(Conversation).where(Conversation.id == conv_id)
                )
                return result.rowcount > 0
        except Exception as e:
            _db_unavailable(f"delete_conversation: {e}")
            return False

    # ── 메시지 관리 ────────────────────

    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[list] = None,
        follow_ups: Optional[list] = None,
    ) -> int:
        try:
            from .database import get_db, Message, Conversation
            from sqlalchemy import update
            now = datetime.utcnow()
            async with get_db() as db:
                msg = Message(
                    conversation_id=conversation_id,
                    role=role, content=content,
                    citations=citations or [],
                    follow_ups=follow_ups or [],
                    created_at=now,
                )
                db.add(msg)
                await db.flush()
                await db.execute(
                    update(Conversation)
                    .where(Conversation.id == conversation_id)
                    .values(updated_at=now)
                )
                return msg.id
        except Exception as e:
            _db_unavailable(f"add_message: {e}")
            return -1

    async def get_messages(
        self, conversation_id: str, limit: int = 100
    ) -> list[dict]:
        try:
            from .database import get_db, Message
            from sqlalchemy import select
            async with get_db() as db:
                result = await db.execute(
                    select(Message)
                    .where(Message.conversation_id == conversation_id)
                    .order_by(Message.id.asc())
                    .limit(limit)
                )
                rows = result.scalars().all()
                return [
                    {
                        "id": r.id, "conversation_id": r.conversation_id,
                        "role": r.role, "content": r.content,
                        "citations": r.citations or [],
                        "follow_ups": r.follow_ups or [],
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ]
        except Exception as e:
            _db_unavailable(f"get_messages: {e}")
            return []

    # ── 사용량 추적 ────────────────────

    async def track_usage(
        self,
        provider: str,
        endpoint: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: int = 0,
        cost_estimate: float = 0.0,
    ):
        try:
            from .database import get_db, UsageLog
            now = datetime.utcnow()
            async with get_db() as db:
                log = UsageLog(
                    provider=provider, endpoint=endpoint,
                    input_tokens=input_tokens, output_tokens=output_tokens,
                    total_tokens=input_tokens + output_tokens,
                    latency_ms=latency_ms, cost_estimate=cost_estimate,
                    created_at=now,
                )
                db.add(log)
        except Exception as e:
            _db_unavailable(f"track_usage: {e}")

    async def get_usage_summary(self, days: int = 30) -> dict:
        empty = {
            "total_requests": 0, "total_input_tokens": 0,
            "total_output_tokens": 0, "total_tokens": 0,
            "avg_latency_ms": 0, "total_cost": 0,
            "by_provider": [],
        }
        try:
            from .database import get_db, UsageLog
            from sqlalchemy import select, func
            cutoff = datetime.utcnow() - timedelta(days=days)
            async with get_db() as db:
                row = await db.execute(
                    select(
                        func.count(UsageLog.id).label("total_requests"),
                        func.coalesce(func.sum(UsageLog.input_tokens), 0).label("total_input_tokens"),
                        func.coalesce(func.sum(UsageLog.output_tokens), 0).label("total_output_tokens"),
                        func.coalesce(func.sum(UsageLog.total_tokens), 0).label("total_tokens"),
                        func.coalesce(func.avg(UsageLog.latency_ms), 0).label("avg_latency_ms"),
                        func.coalesce(func.sum(UsageLog.cost_estimate), 0).label("total_cost"),
                    ).where(UsageLog.created_at >= cutoff)
                )
                summary = dict(row.mappings().first() or empty)

                provider_rows = await db.execute(
                    select(
                        UsageLog.provider,
                        func.count(UsageLog.id).label("requests"),
                        func.coalesce(func.sum(UsageLog.total_tokens), 0).label("tokens"),
                        func.coalesce(func.sum(UsageLog.cost_estimate), 0).label("cost"),
                    )
                    .where(UsageLog.created_at >= cutoff)
                    .group_by(UsageLog.provider)
                )
                summary["by_provider"] = [dict(r._mapping) for r in provider_rows.all()]
                return summary
        except Exception as e:
            _db_unavailable(f"get_usage_summary: {e}")
            return empty

    # ── 가이드 저장 ────────────────────

    async def save_guide(
        self, guide_type: str, title: str, content: str, document_ids: list[str]
    ) -> int:
        try:
            from .database import get_db, NotebookGuide
            now = datetime.utcnow()
            async with get_db() as db:
                guide = NotebookGuide(
                    guide_type=guide_type, title=title,
                    content=content, document_ids=document_ids,
                    created_at=now,
                )
                db.add(guide)
                await db.flush()
                return guide.id
        except Exception as e:
            _db_unavailable(f"save_guide: {e}")
            return -1

    async def list_guides(self, limit: int = 20) -> list[dict]:
        try:
            from .database import get_db, NotebookGuide
            from sqlalchemy import select
            async with get_db() as db:
                result = await db.execute(
                    select(NotebookGuide)
                    .order_by(NotebookGuide.created_at.desc())
                    .limit(limit)
                )
                rows = result.scalars().all()
                return [
                    {
                        "id": r.id, "guide_type": r.guide_type,
                        "title": r.title, "content": r.content,
                        "document_ids": r.document_ids or [],
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ]
        except Exception as e:
            _db_unavailable(f"list_guides: {e}")
            return []

    # ── 문서 메타 ──────────────────

    async def save_document_meta(
        self, doc_id: str, filename: str, file_size: int, status: str = "uploaded"
    ):
        try:
            from .database import get_db, Document
            now = datetime.utcnow()
            async with get_db() as db:
                existing = await db.get(Document, doc_id)
                if existing:
                    existing.filename = filename
                    existing.file_size = file_size
                    existing.status = status
                    existing.updated_at = now
                else:
                    doc = Document(
                        id=doc_id, filename=filename, file_size=file_size,
                        status=status, created_at=now, updated_at=now,
                    )
                    db.add(doc)
        except Exception as e:
            _db_unavailable(f"save_document_meta: {e}")

    async def update_document_status(self, doc_id: str, status: str):
        try:
            from .database import get_db, Document
            from sqlalchemy import update
            async with get_db() as db:
                await db.execute(
                    update(Document)
                    .where(Document.id == doc_id)
                    .values(status=status, updated_at=datetime.utcnow())
                )
        except Exception as e:
            _db_unavailable(f"update_document_status: {e}")


# 싱글톤
_persistence: Optional[PersistenceService] = None


def get_persistence() -> PersistenceService:
    global _persistence
    if _persistence is None:
        _persistence = PersistenceService()
    return _persistence
