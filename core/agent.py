"""Core AI admin agent orchestrating KB, SQLite memory, Gemini Structured Outputs, and code guards."""

from __future__ import annotations

import logging
import re
import threading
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
    MAX_LEAD_NAME_CHARS,
    MAX_LEAD_PHONE_CHARS,
    MAX_LEAD_SERVICE_CHARS,
    MAX_LEAD_TIME_CHARS,
    MAX_USER_MESSAGE_CHARS,
    check_impossible_date,
    detect_cancel_or_reschedule,
    detect_post_lead_modification,
    extract_phone_from_text,
    extract_time_of_day_key,
    format_services_canonical,
    guess_language,
    has_explicit_date,
    match_service_in_kb,
    match_services_in_kb,
    normalize_kz_phone,
    normalize_preferred_time,
    sanitize_booking_confirmation,
    sanitize_draft_field,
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


def _user_rate_limit_text(lang: Language) -> str:
    if lang == "kz":
        return "Тым жиі хабарлама жіберілді. Өтінеміз, бір минут күтіп, қайта жазыңызшы."
    return "Слишком много сообщений подряд. Пожалуйста, подождите минуту и напишите снова."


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
    if "name" in invalid:
        return (
            "Атыңызды қысқаша жазып жіберіңізші (мысалы, Айдос)."
            if lang == "kz"
            else "Напишите, пожалуйста, ваше имя коротко (например, Азамат)."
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


def _is_rate_limit_429(exc: Exception) -> bool:
    for attr in ("code", "status_code"):
        if getattr(exc, attr, None) == 429:
            return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _lead_saved_reply(lead: LeadRecord, kb: KnowledgeBaseData, lang: Language) -> str:
    if lang == "kz":
        matched = match_services_in_kb(lead.service, kb)
        service_title = (
            format_services_canonical(matched, "kz") if matched else lead.service
        )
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
        return "Сұрағыңызды менеджерге жібердім, ол сізбен хабарласады."
    return "Передал ваш вопрос менеджеру, он с вами свяжется."


def _format_draft_change_prefix(
    *,
    service_changed: bool,
    time_changed: bool,
    new_service: str | None,
    new_time: str | None,
    kb: KnowledgeBaseData,
    lang: Language,
) -> str:
    parts: list[str] = []
    if service_changed and new_service:
        if lang == "kz":
            matched = match_services_in_kb(new_service, kb)
            title = format_services_canonical(matched, "kz") if matched else new_service
            parts.append(f"қызмет — «{title}»")
        else:
            parts.append(f"услуга — «{new_service}»")
    if time_changed and new_time:
        if lang == "kz":
            parts.append(f"уақыт — {new_time}")
        else:
            parts.append(f"дата/время — {new_time}")
    if not parts:
        return ""
    if lang == "kz":
        return f"Деректер жаңартылды: {', '.join(parts)}."
    return f"Обновил данные: {', '.join(parts)}."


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
        rate_limit_cooldown_seconds: int = 60,
        max_message_chars: int = MAX_USER_MESSAGE_CHARS,
        max_user_requests_per_minute: int = 20,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.kb_service = kb_service
        self.leads_repo = leads_repo
        self.memory = memory
        self.tz = ZoneInfo(timezone_name)
        self.history_limit = history_limit
        self.dedup_window_minutes = dedup_window_minutes
        self.rate_limit_cooldown_seconds = rate_limit_cooldown_seconds
        self.max_message_chars = max_message_chars
        self.max_user_requests_per_minute = max_user_requests_per_minute
        self._now_fn = now_fn
        self._rate_limit_lock = threading.Lock()
        self._last_429_user_notice: dict[tuple[str, str], datetime] = {}
        self._last_429_admin_alert: datetime | None = None
        self._user_request_timestamps: dict[tuple[str, str], list[datetime]] = {}
        self._last_user_flood_notice: dict[tuple[str, str], datetime] = {}

    def _now(self) -> datetime:
        if self._now_fn is not None:
            dt = self._now_fn()
            return dt.astimezone(self.tz) if dt.tzinfo else dt.replace(tzinfo=self.tz)
        return datetime.now(self.tz)

    def _prune_rate_tracking_locked(self, now: datetime) -> None:
        window = max(60, self.rate_limit_cooldown_seconds)
        expired_429 = [
            k for k, ts in self._last_429_user_notice.items()
            if (now - ts).total_seconds() >= window
        ]
        for k in expired_429:
            self._last_429_user_notice.pop(k, None)

        expired_flood = [
            k for k, ts in self._last_user_flood_notice.items()
            if (now - ts).total_seconds() >= window
        ]
        for k in expired_flood:
            self._last_user_flood_notice.pop(k, None)

        empty_req_keys: list[tuple[str, str]] = []
        for k, timestamps in self._user_request_timestamps.items():
            kept = [ts for ts in timestamps if 0 <= (now - ts).total_seconds() < 60.0]
            if kept:
                self._user_request_timestamps[k] = kept
            else:
                empty_req_keys.append(k)
        for k in empty_req_keys:
            self._user_request_timestamps.pop(k, None)

    def _check_user_rate_limit(
        self, channel: str, user_id: str, now: datetime
    ) -> tuple[bool, bool]:
        """Return `(is_allowed, should_send_notice)` under a 60s per-user sliding window."""
        if self.max_user_requests_per_minute <= 0:
            return True, False
        key = (channel, user_id)
        with self._rate_limit_lock:
            self._prune_rate_tracking_locked(now)
            recent = self._user_request_timestamps.get(key, [])
            if len(recent) >= self.max_user_requests_per_minute:
                last_notice = self._last_user_flood_notice.get(key)
                should_notify = (
                    last_notice is None
                    or (now - last_notice).total_seconds() >= self.rate_limit_cooldown_seconds
                )
                if should_notify:
                    self._last_user_flood_notice[key] = now
                return False, should_notify
            recent.append(now)
            self._user_request_timestamps[key] = recent
            return True, False

    def handle_message(self, msg: IncomingMessage) -> AgentResult:
        """Process one client message end-to-end with strict code-level guards."""
        now = self._now()
        now_iso = now.isoformat()

        # Rule 4: stay completely silent after human escalation until admin resumes
        if self.memory.is_muted(msg.channel, msg.user_id):
            return AgentResult(reply_text=None, is_muted=True)

        pre_notes: list[str] = []
        raw_stripped = (msg.text or "").strip()
        if self.max_message_chars > 0 and len(raw_stripped) > self.max_message_chars:
            raw_stripped = raw_stripped[: self.max_message_chars]
            pre_notes.append("input_truncated")

        guessed_lang = guess_language(raw_stripped)

        allowed, should_notify_flood = self._check_user_rate_limit(
            msg.channel, msg.user_id, now
        )
        if not allowed:
            return AgentResult(
                reply_text=_user_rate_limit_text(guessed_lang) if should_notify_flood else None,
                is_muted=False,
                detected_lang=guessed_lang,
                validation_notes=[*pre_notes, "user_rate_limited"],
            )

        user_text = raw_stripped
        if msg.has_media:
            media_tag = f"[Клиент отправил {msg.media_type or 'медиа'}]"
            user_text = f"{media_tag} {user_text}".strip()

        draft = self.memory.get_draft(msg.channel, msg.user_id)

        # Code guard 0: cancellation or rescheduling ALWAYS escalates deterministically in code
        cancel_reason = detect_cancel_or_reschedule(user_text)
        if cancel_reason is not None:
            reply_text = _escalation_reply(guessed_lang)
            client_name = draft.name or msg.user_name
            phone = normalize_kz_phone(draft.phone) or extract_phone_from_text(user_text)

            self.memory.add_message(msg.channel, msg.user_id, "user", user_text, now_iso)
            self.memory.add_message(msg.channel, msg.user_id, "assistant", reply_text, now_iso)
            self.memory.set_muted(
                msg.channel,
                msg.user_id,
                reason=cancel_reason,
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
                reason=cancel_reason,
                last_message=user_text,
            )
            return AgentResult(
                reply_text=reply_text,
                is_muted=True,
                detected_lang=guessed_lang,
                intent="escalate",
                escalation_alert=alert,
                draft=draft,
                validation_notes=[*pre_notes, "code_escalation:cancel_or_reschedule"],
            )

        # Code guard 0b: modification after a submitted lead (e.g. "Нет, в пятницу", "только химчистку")
        # -> escalate with old lead + new wish, never create a second lead
        has_active_draft = any(
            (draft.name, draft.phone, draft.service, draft.preferred_time)
        )
        if not has_active_draft and detect_post_lead_modification(user_text):
            prev_lead = self.memory.get_latest_submission(
                msg.channel, msg.user_id, now=now, window_minutes=24 * 60
            )
            if prev_lead is not None:
                reply_text = _escalation_reply(guessed_lang)
                client_name = str(prev_lead.get("name") or msg.user_name or "").strip() or None
                phone = (
                    normalize_kz_phone(str(prev_lead.get("phone") or ""))
                    or extract_phone_from_text(user_text)
                )
                old_summary = (
                    f"{prev_lead.get('service', '—')} | "
                    f"{prev_lead.get('preferred_time', '—')} | "
                    f"{prev_lead.get('name', '—')} ({prev_lead.get('phone', '—')})"
                )
                mod_reason = (
                    f"Изменение отправленной заявки\n"
                    f"Старая заявка: {old_summary}\n"
                    f"Новое пожелание: {user_text}"
                )
                self.memory.add_message(msg.channel, msg.user_id, "user", user_text, now_iso)
                self.memory.add_message(msg.channel, msg.user_id, "assistant", reply_text, now_iso)
                self.memory.set_muted(
                    msg.channel,
                    msg.user_id,
                    reason=mod_reason,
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
                    reason=mod_reason,
                    last_message=user_text,
                )
                return AgentResult(
                    reply_text=reply_text,
                    is_muted=True,
                    detected_lang=guessed_lang,
                    intent="escalate",
                    escalation_alert=alert,
                    draft=draft,
                    validation_notes=[*pre_notes, "code_escalation:post_lead_modification"],
                )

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
                validation_notes=pre_notes,
            )

        history = self.memory.get_recent_messages(
            msg.channel, msg.user_id, limit=self.history_limit
        )
        system_prompt = build_system_prompt(kb=kb, draft=draft, now_almaty=now)

        # Call LLM (transient error -> fallback + admin alert, DO NOT mute; throttle 429 alerts to 1/min)
        try:
            llm_resp = self.llm_client.generate(
                system_prompt=system_prompt,
                history=history,
                user_message=user_text,
            )
        except Exception as exc:
            logger.exception("LLM generation failed")
            reply_out: str | None = _fallback_text(guessed_lang)
            err_alert: SystemErrorAlert | None = SystemErrorAlert(
                channel=msg.channel,
                user_id=msg.user_id,
                client_name=draft.name or msg.user_name,
                username=msg.username,
                profile_url=msg.profile_url,
                error_source="llm",
                error_detail=str(exc),
                last_message=user_text,
            )
            err_notes: list[str] = list(pre_notes)
            if _is_rate_limit_429(exc):
                user_key = (msg.channel, msg.user_id)
                with self._rate_limit_lock:
                    self._prune_rate_tracking_locked(now)
                    last_u = self._last_429_user_notice.get(user_key)
                    if last_u is not None and (now - last_u).total_seconds() < self.rate_limit_cooldown_seconds:
                        reply_out = None
                        err_notes.append("429_user_notice_throttled")
                    else:
                        self._last_429_user_notice[user_key] = now

                    last_a = self._last_429_admin_alert
                    if last_a is not None and (now - last_a).total_seconds() < self.rate_limit_cooldown_seconds:
                        err_alert = None
                        err_notes.append("429_admin_alert_throttled")
                    else:
                        self._last_429_admin_alert = now

            return AgentResult(
                reply_text=reply_out,
                is_muted=False,
                detected_lang=guessed_lang,
                draft=draft,
                error_alert=err_alert,
                validation_notes=err_notes,
            )

        lang: Language = llm_resp.detected_lang
        reply_text = llm_resp.reply_text.strip()
        notes: list[str] = list(pre_notes)
        is_escalation = llm_resp.needs_human or llm_resp.intent == "escalate"
        is_booking = llm_resp.intent == "booking" and not is_escalation

        # Merge newly extracted fields into draft ONLY during an active booking intent
        merged_draft = (
            self._merge_draft(draft, llm_resp.lead_data, user_text, kb)
            if is_booking
            else draft
        )

        # Code guard 1a: impossible calendar date (checks both extracted time and raw message with right year)
        impossible_check = None
        if not is_escalation:
            impossible_check = check_impossible_date(
                merged_draft.preferred_time, now
            ) or check_impossible_date(user_text, now)

        # Code guard 1b: preferred time must not be impossible, in the past, or outside KB working hours
        if impossible_check is not None:
            time_check = impossible_check
            notes.append("invalid_preferred_time:impossible_date")
            if is_booking:
                merged_draft.preferred_time = None
            reply_text = (
                impossible_check.message_kz if lang == "kz" else impossible_check.message_ru
            )
        else:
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
                assert lead_check.normalized_preferred_time is not None
                assert merged_draft.name is not None

                final_preferred_time = lead_check.normalized_preferred_time
                # If client did NOT specify a date in this message (nor in an active draft),
                # prevent LLM from shifting a repeated dateless phrase (e.g. "на 10 утра") to another day.
                if not has_explicit_date(user_text, now) and not has_explicit_date(draft.preferred_time, now):
                    user_resolved = normalize_preferred_time(user_text, now)
                    if has_explicit_date(user_resolved, now):
                        final_preferred_time = user_resolved
                    prev_lead = self.memory.get_latest_submission(
                        msg.channel,
                        msg.user_id,
                        now=now,
                        window_minutes=self.dedup_window_minutes,
                    )
                    if prev_lead is not None:
                        prev_phone = str(prev_lead.get("phone", "")).strip()
                        prev_service = str(prev_lead.get("service", "")).strip().lower()
                        prev_time = str(prev_lead.get("preferred_time", "")).strip()
                        if (
                            prev_phone == lead_check.normalized_phone
                            and prev_service == lead_check.canonical_service.lower()
                            and extract_time_of_day_key(prev_time)
                            == extract_time_of_day_key(final_preferred_time)
                            and prev_time
                        ):
                            final_preferred_time = prev_time

                lead = LeadRecord(
                    created_at=now.strftime("%Y-%m-%d %H:%M:%S"),
                    channel=msg.channel,
                    user_id=msg.user_id,
                    name=merged_draft.name.strip(),
                    phone=lead_check.normalized_phone,
                    service=lead_check.canonical_service,
                    preferred_time=final_preferred_time,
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
                if "name" in lead_check.invalid_fields:
                    merged_draft.name = None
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
                elif "name" in lead_check.invalid_fields and time_check.is_valid:
                    notes.append("invalid_name_detected")
                    reply_text = _missing_field_prompt([], ["name"], lang)

                # Code guard 5: never say "заявка принята" / "өтініміңіз қабылданды" before lead is saved
                fallback_missing = _missing_field_prompt(
                    lead_check.missing_fields, lead_check.invalid_fields, lang
                )
                reply_text, was_premature = sanitize_premature_lead_acceptance(
                    reply_text, fallback_missing
                )
                if was_premature:
                    notes.append("premature_lead_acceptance_blocked")

                # Code guard 6: confirm updated service or date/time when changed in active draft
                service_changed = bool(
                    draft.service
                    and merged_draft.service
                    and draft.service.strip().lower() != merged_draft.service.strip().lower()
                )
                new_time_norm = (
                    normalize_preferred_time(merged_draft.preferred_time, now)
                    if merged_draft.preferred_time and time_check.is_valid
                    else None
                )
                prev_time_norm = (
                    normalize_preferred_time(draft.preferred_time, now)
                    if draft.preferred_time
                    else None
                )
                time_changed = bool(
                    draft.preferred_time
                    and new_time_norm
                    and prev_time_norm != new_time_norm
                )
                if service_changed or time_changed:
                    reply_l = reply_text.lower()
                    need_service = bool(
                        service_changed
                        and merged_draft.service
                        and merged_draft.service.lower() not in reply_l
                    )
                    need_time = bool(
                        time_changed
                        and new_time_norm
                        and new_time_norm.lower() not in reply_l
                    )
                    if need_service or need_time:
                        prefix = _format_draft_change_prefix(
                            service_changed=service_changed,
                            time_changed=time_changed,
                            new_service=merged_draft.service,
                            new_time=new_time_norm,
                            kb=kb,
                            lang=lang,
                        )
                        if prefix:
                            reply_text = f"{prefix} {reply_text}".strip()
                            notes.append("draft_update_confirmed")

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
        raw_name = (
            incoming.name.strip()
            if incoming.name and incoming.name.strip()
            else existing.name
        )
        # Preserve overlong raw length by capping slightly above MAX_LEAD_NAME_CHARS so validator can flag >80
        name = sanitize_draft_field(raw_name, MAX_LEAD_NAME_CHARS + 1)

        raw_phone = incoming.phone if incoming.phone and incoming.phone.strip() else None
        if not raw_phone:
            raw_phone = extract_phone_from_text(user_text)
        if raw_phone:
            norm = normalize_kz_phone(raw_phone)
            phone = norm if norm else sanitize_draft_field(raw_phone, MAX_LEAD_PHONE_CHARS)
        else:
            phone = sanitize_draft_field(existing.phone, MAX_LEAD_PHONE_CHARS)

        raw_service = (
            sanitize_draft_field(incoming.service, MAX_LEAD_SERVICE_CHARS)
            if incoming.service and incoming.service.strip()
            else sanitize_draft_field(existing.service, MAX_LEAD_SERVICE_CHARS)
        )
        # Preserve ALL services if client listed multiple (unless replacing with "не X, а Y" / "вместо")
        has_replacement_negation = bool(
            re.search(r"\b(?:не\s+\w+|вместо|емес)\b", user_text, re.IGNORECASE)
        )
        user_services = (
            [] if has_replacement_negation else match_services_in_kb(user_text, kb)
        )
        incoming_services = match_services_in_kb(raw_service, kb) if raw_service else []

        if len(user_services) > 1 and len(user_services) > len(incoming_services):
            service: str | None = format_services_canonical(user_services, "ru")
        elif incoming_services:
            service = format_services_canonical(incoming_services, "ru")
        else:
            service = raw_service

        preferred_time = (
            sanitize_draft_field(incoming.preferred_time, MAX_LEAD_TIME_CHARS)
            if incoming.preferred_time and incoming.preferred_time.strip()
            else sanitize_draft_field(existing.preferred_time, MAX_LEAD_TIME_CHARS)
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
