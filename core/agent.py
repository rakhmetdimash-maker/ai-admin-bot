"""Core AI admin agent orchestrating KB, SQLite memory, Gemini Structured Outputs, and code guards."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Callable, Protocol
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types

from core.memory import ConversationMemory
from core.prompts import build_system_prompt
from core.schemas import (
    AgentResponse,
    AgentResult,
    EscalationAlert,
    IncomingMessage,
    Language,
    LeadData,
    SystemErrorAlert,
)
from core.validators import (
    extract_phone_from_text,
    guess_language,
    match_service_in_kb,
    normalize_kz_phone,
    sanitize_booking_confirmation,
    sanitize_free_slot_promise,
    sanitize_premature_lead_acceptance,
    validate_lead_completeness,
    validate_preferred_time,
    validate_prices_in_reply,
)
from services.knowledge_base import KnowledgeBaseData, KnowledgeBaseError, KnowledgeBaseService
from services.leads_repo import LeadRecord, LeadsRepoError, LeadsRepository

logger = logging.getLogger(__name__)


class LLMClient(Protocol):
    """Abstract LLM interface enabling fake/mock clients in tests without API keys."""

    def generate(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> AgentResponse: ...


def _is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True for transient Gemini 429 (rate limit) and 503 (high demand) errors."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if val in (429, 503):
            return True
    msg = str(exc)
    return any(tok in msg for tok in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))


class GeminiLLMClient:
    """Production LLM client using `google-genai` Structured Outputs with 429/503 retries."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        *,
        max_retries: int = 2,
        retry_delay_seconds: float = 3.0,
        sleep_fn: Callable[[float], None] | None = None,
        client: Any | None = None,
    ) -> None:
        if client is None and not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiLLMClient.")
        self.model = model
        self.max_retries = max_retries
        self.retry_delay_seconds = retry_delay_seconds
        self._sleep = sleep_fn or time.sleep
        self.client = client if client is not None else genai.Client(api_key=api_key)

    def generate(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> AgentResponse:
        contents: list[types.Content] = []
        for item in history:
            role = "user" if item["role"] == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=item["text"])])
            )
        contents.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_message)])
        )

        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        response_schema=AgentResponse,
                        temperature=0.2,
                    ),
                )
                break
            except Exception as exc:
                if attempt < self.max_retries and _is_retryable_gemini_error(exc):
                    delay = self.retry_delay_seconds * (attempt + 1)
                    logger.warning(
                        "Transient Gemini error (%s); retry %d/%d in %.1fs",
                        exc.__class__.__name__,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise

        assert response is not None
        if response.parsed is not None:
            if isinstance(response.parsed, AgentResponse):
                return response.parsed
            return AgentResponse.model_validate(response.parsed)
        if response.text:
            return AgentResponse.model_validate_json(response.text)
        raise RuntimeError("Empty response returned by Gemini API.")


def _fallback_text(lang: Language) -> str:
    if lang == "kz":
        return (
            "Кешіріңіз, қазір техникалық кідіріс орын алды. "
            "Бірнеше минуттан кейін қайта жазып көріңізші — біз хабарламаңызды менеджерге де жібердік."
        )
    return (
        "Извините, сейчас небольшой технический сбой. "
        "Попробуйте написать чуть позже — мы уже уведомили администратора."
    )


def _missing_field_prompt(
    missing: list[str], invalid: list[str], lang: Language
) -> str:
    if "phone" in invalid:
        return (
            "Номер телефона көрсетілген форматта дұрыс емес сияқты. "
            "Қазақстандық нөміріңізді жазыңызшы (мысалы, +7 701 123 45 67)."
            if lang == "kz"
            else "Похоже, номер телефона указан не полностью. Напишите, пожалуйста, номер в формате +7 7XX XXX XX XX."
        )
    if "service" in invalid:
        return (
            "Нақты қай қызмет керек екенін прайстан нақтылап жазыңызшы."
            if lang == "kz"
            else "Уточните, пожалуйста, какая именно услуга из прайса вас интересует."
        )

    labels_ru = {
        "service": "услугу",
        "preferred_time": "желаемую дату и время",
        "name": "ваше имя",
        "phone": "номер телефона",
    }
    labels_kz = {
        "service": "қызмет түрін",
        "preferred_time": "ыңғайлы күн мен уақытты",
        "name": "атыңызды",
        "phone": "телефон нөміріңізді",
    }
    if lang == "kz":
        parts = [labels_kz[f] for f in missing if f in labels_kz]
        return f"Өтінімді менеджерге жіберу үшін {', '.join(parts)} жазып жіберіңізші."
    parts = [labels_ru[f] for f in missing if f in labels_ru]
    return f"Чтобы передать заявку менеджеру на подтверждение, подскажите, пожалуйста, {', '.join(parts)}."


def _safe_price_correction(
    service_name: str | None, kb: KnowledgeBaseData, lang: Language
) -> str:
    matched = match_service_in_kb(service_name, kb)
    if matched:
        if lang == "kz":
            title = matched.service_kz or matched.service_ru
            return (
                f"«{title}» қызметінің бағасы — {matched.display_price}. "
                f"Нақты ақпарат пен бос уақытты менеджер растайды."
            )
        return (
            f"Стоимость услуги «{matched.service_ru}» по прайсу — {matched.display_price}. "
            f"Детали и точное время подтвердит менеджер."
        )
    if lang == "kz":
        return "Нақты бағаны менеджер прайс бойынша нақтылап береді. Қай қызмет қызықтыратынын жазыңызшы."
    return "Точную стоимость уточним по прайсу. Подскажите, пожалуйста, какая именно услуга вас интересует?"


def _duplicate_lead_reply(lang: Language) -> str:
    if lang == "kz":
        return (
            "Бұл өтініміңіз бізде тіркеліп қойған. "
            "Менеджер жақын арада сізбен хабарласып, уақытты растайды."
        )
    return (
        "Ваша заявка уже принята и передана менеджеру — "
        "он скоро свяжется с вами для подтверждения времени."
    )


def _lead_saved_reply(lead: LeadRecord, kb: KnowledgeBaseData, lang: Language) -> str:
    if lang == "kz":
        matched = match_service_in_kb(lead.service, kb)
        service_title = (matched.service_kz or lead.service) if matched else lead.service
        return (
            f"Рахмет, {lead.name}! «{service_title}» қызметіне ({lead.preferred_time}) "
            f"өтініміңіз қабылданып, менеджерге жіберілді — ол {lead.phone} нөмірі арқылы "
            f"сізбен хабарласып, уақытты растайды."
        )
    return (
        f"Спасибо, {lead.name}! Ваша заявка на «{lead.service}» ({lead.preferred_time}) "
        f"передана менеджеру — он свяжется с вами по номеру {lead.phone} и подтвердит время."
    )


def _escalation_reply(lang: Language) -> str:
    if lang == "kz":
        return "Сұрағыңыз менеджерге жіберілді — ол жақын арада сізбен хабарласады."
    return "Ваш вопрос уже передан менеджеру — он свяжется с вами в ближайшее время."


class AdminAgent:
    """Core dialog processor isolating business rules from messaging channels."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        kb_service: KnowledgeBaseService,
        leads_repo: LeadsRepository,
        memory: ConversationMemory,
        timezone_name: str = "Asia/Almaty",
        history_limit: int = 10,
        dedup_window_minutes: int = 60,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.kb_service = kb_service
        self.leads_repo = leads_repo
        self.memory = memory
        self.tz = ZoneInfo(timezone_name)
        self.history_limit = history_limit
        self.dedup_window_minutes = dedup_window_minutes
        self._now_fn = now_fn

    def _now(self) -> datetime:
        if self._now_fn is not None:
            dt = self._now_fn()
            return dt.astimezone(self.tz) if dt.tzinfo else dt.replace(tzinfo=self.tz)
        return datetime.now(self.tz)

    def handle_message(self, msg: IncomingMessage) -> AgentResult:
        """Process one client message end-to-end with strict code-level guards."""
        now = self._now()
        now_iso = now.isoformat()

        # Rule 4: stay completely silent after human escalation until admin resumes
        if self.memory.is_muted(msg.channel, msg.user_id):
            return AgentResult(reply_text=None, is_muted=True)

        guessed_lang = guess_language(msg.text)
        user_text = msg.text.strip()
        if msg.has_media:
            media_tag = f"[Клиент отправил {msg.media_type or 'медиа'}]"
            user_text = f"{media_tag} {user_text}".strip()

        # Load KB (transient error -> fallback + admin alert, DO NOT mute)
        try:
            kb = self.kb_service.get_kb()
        except KnowledgeBaseError as exc:
            logger.exception("Knowledge base load failed")
            return AgentResult(
                reply_text=_fallback_text(guessed_lang),
                is_muted=False,
                detected_lang=guessed_lang,
                error_alert=SystemErrorAlert(
                    channel=msg.channel,
                    user_id=msg.user_id,
                    client_name=msg.user_name,
                    username=msg.username,
                    profile_url=msg.profile_url,
                    error_source="knowledge_base",
                    error_detail=str(exc),
                    last_message=user_text,
                ),
            )

        history = self.memory.get_recent_messages(
            msg.channel, msg.user_id, limit=self.history_limit
        )
        draft = self.memory.get_draft(msg.channel, msg.user_id)
        system_prompt = build_system_prompt(kb=kb, draft=draft, now_almaty=now)

        # Call LLM (transient error -> fallback + admin alert, DO NOT mute)
        try:
            llm_resp = self.llm_client.generate(
                system_prompt=system_prompt,
                history=history,
                user_message=user_text,
            )
        except Exception as exc:
            logger.exception("LLM generation failed")
            return AgentResult(
                reply_text=_fallback_text(guessed_lang),
                is_muted=False,
                detected_lang=guessed_lang,
                draft=draft,
                error_alert=SystemErrorAlert(
                    channel=msg.channel,
                    user_id=msg.user_id,
                    client_name=draft.name or msg.user_name,
                    username=msg.username,
                    profile_url=msg.profile_url,
                    error_source="llm",
                    error_detail=str(exc),
                    last_message=user_text,
                ),
            )

        lang: Language = llm_resp.detected_lang
        reply_text = llm_resp.reply_text.strip()
        notes: list[str] = []
        is_escalation = llm_resp.needs_human or llm_resp.intent == "escalate"
        is_booking = llm_resp.intent == "booking" and not is_escalation

        # Merge newly extracted fields into draft ONLY during an active booking intent
        merged_draft = (
            self._merge_draft(draft, llm_resp.lead_data, user_text, kb)
            if is_booking
            else draft
        )

        # Code guard 1: preferred time must not be in the past or outside KB working hours
        time_check = (
            validate_preferred_time(merged_draft.preferred_time, now, kb.work_hours)
            if is_booking
            else validate_preferred_time(None, now, kb.work_hours)
        )
        if is_booking and not time_check.is_valid:
            notes.append(f"invalid_preferred_time:{time_check.reason}")
            merged_draft.preferred_time = None
            reply_text = (
                time_check.message_kz if lang == "kz" else time_check.message_ru
            )

        # Code guard 2: verify every KZT price mentioned in reply exists in KB
        prices_ok, bad_prices = validate_prices_in_reply(reply_text, kb)
        if not prices_ok:
            notes.append(f"unverified_prices:{bad_prices}")
            service_hint = llm_resp.lead_data.service or merged_draft.service
            reply_text = _safe_price_correction(service_hint, kb, lang)

        # Code guard 3: RU/KZ filter against "вы записаны" / "сіз жазылдыңыз"
        reply_text, was_sanitized = sanitize_booking_confirmation(reply_text, lang)
        if was_sanitized:
            notes.append("sanitized_booking_confirmation")

        # Code guard 3b: RU/KZ filter against promising free booking slots/windows
        reply_text, had_free_slot = sanitize_free_slot_promise(reply_text, lang)
        if had_free_slot:
            notes.append("free_slot_promise_blocked")

        # Handle escalation (human handoff -> deterministic RU/KZ template + mute until admin command)
        if is_escalation:
            reason = llm_resp.escalation_reason or "Требуется участие менеджера"
            client_name = (
                (llm_resp.lead_data.name or "").strip()
                or draft.name
                or msg.user_name
            )
            phone = (
                normalize_kz_phone(llm_resp.lead_data.phone)
                or normalize_kz_phone(draft.phone)
                or extract_phone_from_text(user_text)
            )
            reply_text = _escalation_reply(lang)

            self.memory.add_message(msg.channel, msg.user_id, "user", user_text, now_iso)
            self.memory.add_message(msg.channel, msg.user_id, "assistant", reply_text, now_iso)
            self.memory.set_muted(
                msg.channel,
                msg.user_id,
                reason=reason,
                muted_at=now_iso,
                client_name=client_name,
                username=msg.username,
                phone=phone,
            )

            alert = EscalationAlert(
                channel=msg.channel,
                user_id=msg.user_id,
                client_name=client_name,
                username=msg.username,
                profile_url=msg.profile_url,
                phone=phone,
                reason=reason,
                last_message=user_text,
            )
            return AgentResult(
                reply_text=reply_text,
                is_muted=True,
                detected_lang=lang,
                intent="escalate",
                escalation_alert=alert,
                draft=draft,
                validation_notes=notes,
            )

        lead_created: LeadRecord | None = None
        lead_pending_retry = False
        lead_duplicate = False
        error_alert: SystemErrorAlert | None = None

        if is_booking:
            # Code guard 4: verify lead completeness strictly in code
            lead_check = validate_lead_completeness(merged_draft, kb, now)
            if lead_check.is_complete:
                assert lead_check.normalized_phone is not None
                assert lead_check.canonical_service is not None
                assert merged_draft.name is not None
                assert merged_draft.preferred_time is not None

                lead = LeadRecord(
                    created_at=now.strftime("%Y-%m-%d %H:%M:%S"),
                    channel=msg.channel,
                    user_id=msg.user_id,
                    name=merged_draft.name.strip(),
                    phone=lead_check.normalized_phone,
                    service=lead_check.canonical_service,
                    preferred_time=merged_draft.preferred_time.strip(),
                    status="Новая",
                )
                sub_id, is_dup = self.memory.register_lead_submission(
                    channel=msg.channel,
                    user_id=msg.user_id,
                    phone=lead.phone,
                    service=lead.service,
                    preferred_time=lead.preferred_time,
                    payload_json=lead.model_dump_json(),
                    now=now,
                    window_minutes=self.dedup_window_minutes,
                )
                if is_dup:
                    lead_duplicate = True
                    notes.append("duplicate_lead_blocked")
                    reply_text = _duplicate_lead_reply(lang)
                    self.memory.clear_draft(msg.channel, msg.user_id)
                    merged_draft = LeadData()
                else:
                    assert sub_id is not None
                    try:
                        self.leads_repo.save_lead(lead)
                        self.memory.mark_submission_sent(sub_id, now_iso)
                        lead_created = lead
                    except LeadsRepoError as exc:
                        logger.exception("Lead persistence failed; queued as pending")
                        self.memory.mark_submission_failed(sub_id, str(exc))
                        lead_created = lead
                        lead_pending_retry = True
                        notes.append("lead_queued_pending")
                        error_alert = SystemErrorAlert(
                            channel=msg.channel,
                            user_id=msg.user_id,
                            client_name=lead.name,
                            username=msg.username,
                            profile_url=msg.profile_url,
                            error_source="leads_repo",
                            error_detail=str(exc),
                            last_message=user_text,
                        )
                    reply_text = _lead_saved_reply(lead, kb, lang)
                    self.memory.clear_draft(msg.channel, msg.user_id)
                    merged_draft = LeadData()
            else:
                if "phone" in lead_check.invalid_fields:
                    merged_draft.phone = None
                # If LLM prematurely thought the lead was complete, gently ask for missing/invalid data
                if llm_resp.is_lead_complete and time_check.is_valid:
                    notes.append(
                        f"llm_complete_overridden:missing={lead_check.missing_fields},invalid={lead_check.invalid_fields}"
                    )
                    reply_text = _missing_field_prompt(
                        lead_check.missing_fields, lead_check.invalid_fields, lang
                    )
                elif "phone" in lead_check.invalid_fields and time_check.is_valid:
                    notes.append("invalid_phone_detected")
                    reply_text = _missing_field_prompt([], ["phone"], lang)

                # Code guard 5: never say "заявка принята" / "өтініміңіз қабылданды" before lead is saved
                fallback_missing = _missing_field_prompt(
                    lead_check.missing_fields, lead_check.invalid_fields, lang
                )
                reply_text, was_premature = sanitize_premature_lead_acceptance(
                    reply_text, fallback_missing
                )
                if was_premature:
                    notes.append("premature_lead_acceptance_blocked")

                self.memory.save_draft(msg.channel, msg.user_id, merged_draft, now_iso)
        else:
            # Non-booking (faq/smalltalk): never create a lead or overwrite draft; still block premature acceptance
            fallback_faq = (
                "Сұрағыңызға жауап беруге дайынмын. Нақты не қызықтыратынын жазыңызшы."
                if lang == "kz"
                else "Готов подсказать по услугам и ценам. Напишите, пожалуйста, ваш вопрос."
            )
            reply_text, was_premature = sanitize_premature_lead_acceptance(
                reply_text, fallback_faq
            )
            if was_premature:
                notes.append("premature_lead_acceptance_blocked")

        # Persist conversation turn
        self.memory.add_message(msg.channel, msg.user_id, "user", user_text, now_iso)
        self.memory.add_message(msg.channel, msg.user_id, "assistant", reply_text, now_iso)

        return AgentResult(
            reply_text=reply_text,
            is_muted=False,
            detected_lang=lang,
            intent=llm_resp.intent,
            lead_created=lead_created,
            lead_pending_retry=lead_pending_retry,
            lead_duplicate=lead_duplicate,
            error_alert=error_alert,
            draft=merged_draft,
            validation_notes=notes,
        )

    def _merge_draft(
        self,
        existing: LeadData,
        incoming: LeadData,
        user_text: str,
        kb: KnowledgeBaseData,
    ) -> LeadData:
        name = incoming.name.strip() if incoming.name and incoming.name.strip() else existing.name

        raw_phone = incoming.phone if incoming.phone and incoming.phone.strip() else None
        if not raw_phone:
            raw_phone = extract_phone_from_text(user_text)
        if raw_phone:
            norm = normalize_kz_phone(raw_phone)
            phone = norm if norm else raw_phone.strip()
        else:
            phone = existing.phone

        raw_service = (
            incoming.service.strip()
            if incoming.service and incoming.service.strip()
            else existing.service
        )
        if raw_service:
            matched = match_service_in_kb(raw_service, kb)
            service = matched.service_ru if matched else raw_service
        else:
            service = None

        preferred_time = (
            incoming.preferred_time.strip()
            if incoming.preferred_time and incoming.preferred_time.strip()
            else existing.preferred_time
        )

        return LeadData(
            name=name,
            phone=phone,
            service=service,
            preferred_time=preferred_time,
        )

    def retry_pending_leads(self) -> tuple[int, int]:
        """Attempt to resend all pending leads stored in SQLite. Returns `(sent_count, failed_count)`."""
        pending = self.memory.get_pending_submissions()
        sent = 0
        failed = 0
        now_iso = self._now().isoformat()

        for row in pending:
            try:
                lead = LeadRecord.model_validate_json(row["payload_json"])
                self.leads_repo.save_lead(lead)
                self.memory.mark_submission_sent(row["id"], now_iso)
                sent += 1
            except Exception as exc:
                self.memory.mark_submission_failed(row["id"], str(exc))
                failed += 1

        return sent, failed
