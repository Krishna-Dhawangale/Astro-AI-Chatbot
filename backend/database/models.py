import datetime
import uuid
from typing import Any, Dict, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=True)
    email = Column(String(255), nullable=True, index=True)
    birth_date = Column(DateTime, nullable=True)
    birth_hour = Column(Float, nullable=True)
    birth_time_known = Column(Boolean, nullable=False, default=True)
    birth_place = Column(String(255), nullable=True)
    latitude = Column(Float, nullable=True, default=28.6139)
    longitude = Column(Float, nullable=True, default=77.2090)
    timezone = Column(Float, nullable=True, default=5.5)
    lagna = Column(String(100), nullable=True)
    moon_sign = Column(String(100), nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        nullable=False,
    )

    # Relationships
    sessions = relationship("ChatSession", back_populates="user", cascade="all, delete-orphan")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "name": self.name,
            "email": self.email,
            "birth_date": self.birth_date.isoformat() if self.birth_date else None,
            "birth_hour": self.birth_hour,
            "birth_time_known": self.birth_time_known,
            "birth_place": self.birth_place,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "timezone": self.timezone,
            "lagna": self.lagna,
            "moon_sign": self.moon_sign,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    title = Column(String(255), nullable=True)
    birth_profile = Column(JSONB, nullable=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        nullable=False,
    )

    # Relationships
    user = relationship("User", back_populates="sessions")
    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "user_id": str(self.user_id) if self.user_id else None,
            "title": self.title,
            "birth_profile": self.birth_profile,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ChatMessage(Base):
    """
    ChatMessage model with failure tracking and error locking.
    Tracks all user queries, model responses, execution modes, and failure flags.
    Supported execution modes: 'LOCAL', 'HYBRID', 'LLM', 'UNRESOLVED', 'CRASH_FALLBACK'.
    """
    __tablename__ = "chat_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("chat_sessions.id", ondelete="CASCADE"), nullable=True, index=True)
    user_query = Column(Text, nullable=False)
    bot_response = Column(Text, nullable=False)
    execution_mode = Column(String(50), nullable=False, default="LOCAL")  # LOCAL, HYBRID, LLM, UNRESOLVED, CRASH_FALLBACK
    is_unresolved = Column(Boolean, default=False, nullable=False, index=True)
    timestamp = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        nullable=False,
        index=True,
    )

    # Telemetry and calculation metadata
    detected_intents = Column(JSONB, nullable=True)
    input_tokens = Column(Integer, default=0, nullable=False)
    output_tokens = Column(Integer, default=0, nullable=False)
    calculation_footer = Column(Text, nullable=True)

    # Relationships
    session = relationship("ChatSession", back_populates="messages")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": str(self.id),
            "session_id": str(self.session_id) if self.session_id else None,
            "user_query": self.user_query,
            "bot_response": self.bot_response,
            "execution_mode": self.execution_mode,
            "is_unresolved": self.is_unresolved,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "detected_intents": self.detected_intents,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "calculation_footer": self.calculation_footer,
        }


class BirthChart(Base):
    """
    Pseudonymous birth-chart registry linking multiple Q&A examples to one chart_id
    without exposing user PII (name, email) into training datasets.
    Keyed by normalized birth-profile & calculation-config fingerprint.
    """
    __tablename__ = "birth_charts"
    __table_args__ = (
        CheckConstraint("cohort IN ('benchmark_500', 'expanded_curated', 'live_user')", name="ck_birth_charts_cohort"),
        CheckConstraint("split IN ('train', 'val', 'unassigned')", name="ck_birth_charts_split"),
    )

    chart_id = Column(String(64), primary_key=True)
    synthetic_profile_id = Column(String(64), nullable=True, index=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    profile_hash = Column(String(64), unique=True, nullable=False, index=True)
    birth_date = Column(String(32), nullable=True)
    birth_time = Column(String(32), nullable=True)
    birth_time_known = Column(Boolean, nullable=False, default=True)
    birthplace = Column(String(255), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    timezone = Column(Float, nullable=True)
    age_group = Column(String(32), nullable=True)
    calculation_context = Column(JSONB, nullable=False, default=dict)
    chart_facts = Column(JSONB, nullable=False, default=dict)
    timing_information = Column(JSONB, nullable=False, default=dict)
    transit_information = Column(JSONB, nullable=False, default=dict)
    reference_date = Column(String(64), nullable=True)
    verification_status = Column(String(32), nullable=False, default="pending", index=True)
    chart_facts_version = Column(String(32), nullable=False, default="v1.0")
    chart_profile_version = Column(String(32), nullable=False, default="v1.0")
    calculation_engine_version = Column(String(64), nullable=False, default="lahiri_v1")
    calculation_config = Column(JSONB, nullable=False, default=lambda: {"ayanamsa": "Lahiri", "house_system": "Whole-Sign"})
    cohort = Column(String(32), nullable=False, default="live_user", index=True)
    split = Column(String(16), nullable=False, default="unassigned", index=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        nullable=False,
    )

    examples = relationship("DatasetExample", back_populates="chart", cascade="all, delete-orphan")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chart_id": self.chart_id,
            "birth_time_known": self.birth_time_known,
            "chart_facts": self.chart_facts,
            "chart_facts_version": self.chart_facts_version,
            "chart_profile_version": self.chart_profile_version,
            "calculation_engine_version": self.calculation_engine_version,
            "calculation_config": self.calculation_config,
            "cohort": self.cohort,
            "split": self.split,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class DatasetExample(Base):
    """
    Structured Q&A dataset record with review gate, provenance metadata, and
    strict separation between user-facing response and internal structured rationale.
    """
    __tablename__ = "dataset_examples"
    __table_args__ = (
        CheckConstraint(
            "question_type IN ('career', 'marriage', 'finance', 'education', 'property', 'health', 'multi_domain', 'dasha_timing')",
            name="ck_dataset_examples_question_type",
        ),
        CheckConstraint(
            "verdict IN ('favorable', 'mixed', 'challenging', 'unavailable')",
            name="ck_dataset_examples_verdict",
        ),
        CheckConstraint(
            "source IN ('live_user', 'synthetic_test', 'curated')",
            name="ck_dataset_examples_source",
        ),
        CheckConstraint(
            "review_status IN ('pending', 'approved', 'rejected')",
            name="ck_dataset_examples_review_status",
        ),
        CheckConstraint(
            "split IN ('train', 'val', 'unassigned')",
            name="ck_dataset_examples_split",
        ),
    )

    example_id = Column(String(64), primary_key=True)
    chart_id = Column(String(64), ForeignKey("birth_charts.chart_id", ondelete="CASCADE"), nullable=False, index=True)
    question_id = Column(String(64), nullable=True, index=True)
    question_type = Column(String(32), nullable=False, index=True)
    user_question = Column(Text, nullable=False)
    user_context = Column(JSONB, nullable=True)
    question = Column(JSONB, nullable=True)
    calculation_context = Column(JSONB, nullable=True)
    conversation_history = Column(JSONB, nullable=True)
    chart_facts = Column(JSONB, nullable=False, default=dict)
    timing_context = Column(JSONB, nullable=True)
    reasoning_context = Column(JSONB, nullable=True)
    answer_plan = Column(JSONB, nullable=True)
    fired_rules = Column(JSONB, nullable=False, default=list)
    citations = Column(JSONB, nullable=False, default=list)
    verdict = Column(String(32), nullable=False, index=True)
    rationale = Column(JSONB, nullable=True)
    response = Column(Text, nullable=False)
    provenance = Column(JSONB, nullable=True)
    quality_control = Column(JSONB, nullable=True)
    verification_status = Column(String(32), nullable=False, default="pending", index=True)
    source = Column(String(32), nullable=False, default="live_user", index=True)
    chart_facts_version = Column(String(32), nullable=False, default="v1.0")
    rule_engine_version = Column(String(32), nullable=False, default="stage8_v1")
    teacher_model = Column(String(64), nullable=True)
    review_status = Column(String(24), nullable=False, default="pending", index=True)
    dataset_version = Column(String(32), nullable=False, default="live_v1", index=True)
    split = Column(String(16), nullable=False, default="unassigned", index=True)
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        default=lambda: datetime.datetime.now(datetime.timezone.utc),
        nullable=False,
    )
    reviewed_at = Column(DateTime(timezone=True), nullable=True)
    reviewed_by = Column(String(128), nullable=True)

    chart = relationship("BirthChart", back_populates="examples")

    def to_anonymized_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "chart_id": self.chart_id,
            "question_id": self.question_id,
            "chart_facts": self.chart_facts,
            "fired_rules": self.fired_rules or [],
            "verdict": self.verdict,
            "question_type": self.question_type,
            "user_question": self.user_question,
            "conversation_history": self.conversation_history or [],
            "response": self.response,
            "citations": self.citations or [],
            "rationale": self.rationale,
            "source": self.source,
            "chart_facts_version": self.chart_facts_version,
            "rule_engine_version": self.rule_engine_version,
            "teacher_model": self.teacher_model,
            "split": self.split,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
            "reviewed_by": self.reviewed_by,
        }
