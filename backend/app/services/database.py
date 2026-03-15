"""PostgreSQL 데이터베이스 레이어

SQLAlchemy 2.0 async + asyncpg 기반
- 문서 메타데이터
- 대화/메시지 기록
- 사용량 추적
- Notebook 가이드
"""

import logging
from datetime import datetime
from typing import Optional, AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import (
    Column, String, Integer, BigInteger, Float, Text, DateTime, Boolean,
    ForeignKey, Index, JSON, func, text,
)
from sqlalchemy.ext.asyncio import (
    AsyncSession, create_async_engine, async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase, relationship

from ..config import get_settings

logger = logging.getLogger(__name__)


# ── ORM Base ──────────────────────────────

class Base(DeclarativeBase):
    pass


# ── 모델 정의 ─────────────────────────────

class Document(Base):
    __tablename__ = "documents"

    id = Column(String(100), primary_key=True)
    filename = Column(String(500), nullable=False)
    file_size = Column(BigInteger, default=0)
    content_type = Column(String(100), default="")
    status = Column(String(20), default="uploaded")  # uploaded / embedding / ready / error
    file_path = Column(Text, default="")
    file_uuid = Column(String(200), default="")       # FabriX UUID
    embed_file_uuid = Column(String(200), default="")
    text_content = Column(Text, default="")            # 추출된 텍스트 (ES/Milvus 인덱싱용)
    summary = Column(Text, default="")
    tags = Column(JSON, default=list)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(String(100), primary_key=True)
    title = Column(String(500), default="")
    focus_mode = Column(String(50), default="balanced")
    document_ids = Column(JSON, default=list)
    created_at = Column(DateTime, default=func.now())
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String(100), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(20), nullable=False)  # user / assistant / system
    content = Column(Text, nullable=False)
    citations = Column(JSON, default=list)
    follow_ups = Column(JSON, default=list)
    web_sources = Column(JSON, default=list)
    grounding_score = Column(Float, default=0.0)
    focus_mode = Column(String(50), default="")
    created_at = Column(DateTime, default=func.now())

    conversation = relationship("Conversation", back_populates="messages")

    __table_args__ = (
        Index("idx_messages_conv_id", "conversation_id"),
    )


class UsageLog(Base):
    __tablename__ = "usage_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    provider = Column(String(50), nullable=False)
    endpoint = Column(String(200), nullable=False)
    input_tokens = Column(Integer, default=0)
    output_tokens = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    latency_ms = Column(Integer, default=0)
    cost_estimate = Column(Float, default=0.0)
    created_at = Column(DateTime, default=func.now())

    __table_args__ = (
        Index("idx_usage_provider_date", "provider", "created_at"),
    )


class NotebookGuide(Base):
    __tablename__ = "notebook_guides"

    id = Column(Integer, primary_key=True, autoincrement=True)
    guide_type = Column(String(50), nullable=False)
    title = Column(String(500), nullable=False)
    content = Column(Text, nullable=False)
    document_ids = Column(JSON, default=list)
    created_at = Column(DateTime, default=func.now())


# ── 엔진 & 세션 팩토리 ───────────────────

_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.postgres_dsn,
            echo=False,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            pool_recycle=3600,
        )
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(), class_=AsyncSession, expire_on_commit=False,
        )
    return _session_factory


@asynccontextmanager
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """비동기 DB 세션 컨텍스트 매니저"""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db():
    """테이블 생성 (앱 시작 시 호출)"""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("PostgreSQL 테이블 초기화 완료")


async def close_db():
    """DB 연결 종료"""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
    logger.info("PostgreSQL 연결 종료")
