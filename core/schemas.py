"""Core Pydantic schemas for incoming messages, LLM structured output, and results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from services.leads_repo import LeadRecord

Language = Literal["ru", "kz"]
Intent = Literal["faq", "booking", "escalate", "smalltalk"]


class IncomingMessage(BaseModel):
    """Channel-agnostic incoming client message."""

    channel: str = "telegram"
    user_id: str
    text: str
    user_name: str | None = None
    username: str | None = None
    profile_url: str | None = None
    has_media: bool = False
    media_type: str | None = None


class LeadData(BaseModel):
    """Draft or extracted lead fields."""

    name: str | None = None
    phone: str | None = None
    service: str | None = None
    preferred_time: str | None = None


class AgentResponse(BaseModel):
    """Strict JSON schema for Gemini Structured Outputs."""

    reply_text: str = Field(..., description="Short, polite reply in the client's language.")
    detected_lang: Language = Field(..., description="Client language: ru or kz.")
    intent: Intent = Field(..., description="Detected intent: faq, booking, escalate, or smalltalk.")
    lead_data: LeadData = Field(default_factory=LeadData)
    is_lead_complete: bool = Field(
        default=False,
        description="Whether all 4 lead fields appear collected (verified again in code).",
    )
    needs_human: bool = Field(
        default=False,
        description="True for bargaining, damage assessment by photo, complaints, or missing KB info.",
    )
    escalation_reason: str | None = Field(
        default=None,
        description="Short reason for admin alert when needs_human is True.",
    )


class EscalationAlert(BaseModel):
    """Structured escalation payload sent to admin."""

    channel: str
    user_id: str
    client_name: str | None = None
    username: str | None = None
    profile_url: str | None = None
    phone: str | None = None
    reason: str
    last_message: str


class SystemErrorAlert(BaseModel):
    """Structured technical failure alert sent to admin (does NOT mute chat)."""

    channel: str
    user_id: str
    client_name: str | None = None
    username: str | None = None
    profile_url: str | None = None
    error_source: Literal["llm", "knowledge_base", "leads_repo"]
    error_detail: str
    last_message: str


class AgentResult(BaseModel):
    """Outcome of handling one incoming message."""

    reply_text: str | None = None
    is_muted: bool = False
    detected_lang: Language = "ru"
    intent: Intent = "smalltalk"
    lead_created: LeadRecord | None = None
    lead_pending_retry: bool = False
    lead_duplicate: bool = False
    escalation_alert: EscalationAlert | None = None
    error_alert: SystemErrorAlert | None = None
    draft: LeadData = Field(default_factory=LeadData)
    validation_notes: list[str] = Field(default_factory=list)
