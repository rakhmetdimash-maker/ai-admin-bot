"""Integration tests with a FakeLLMClient (no API key required): 15 dialogues + edge-case rules."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from channels.base import format_escalation_alert
from core.agent import AdminAgent, GeminiLLMClient
from core.memory import ConversationMemory
from core.schemas import AgentResponse, IncomingMessage, LeadData
from services.knowledge_base import KnowledgeBaseError, KnowledgeBaseService
from services.leads_repo import LeadRecord, LeadsRepoError, LeadsRepository

ALMATY = ZoneInfo("Asia/Almaty")
FIXED_NOW = datetime(2026, 12, 26, 15, 0, tzinfo=ALMATY)
DIALOGUES_PATH = Path(__file__).resolve().parent / "dialogues.json"
DIALOGUES = json.loads(DIALOGUES_PATH.read_text(encoding="utf-8"))


class QueueFakeLLM:
    """Deterministic fake LLM for keyless pytest runs."""

    def __init__(self, responses: list[AgentResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> AgentResponse:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "history": history,
                "user_message": user_message,
            }
        )
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _make_agent(
    tmp_path: Path,
    llm: QueueFakeLLM,
    *,
    kb_service: KnowledgeBaseService | None = None,
    leads_repo: LeadsRepository | None = None,
    now_dt: datetime = FIXED_NOW,
) -> tuple[AdminAgent, ConversationMemory, LeadsRepository]:
    memory = ConversationMemory(tmp_path / "bot.db")
    kb = kb_service or KnowledgeBaseService(use_mock=True, mock_kb_path="data/mock_kb.json")
    repo = leads_repo or LeadsRepository(
        use_mock=True, mock_leads_path=tmp_path / "mock_leads.json"
    )
    agent = AdminAgent(
        llm_client=llm,
        kb_service=kb,
        leads_repo=repo,
        memory=memory,
        timezone_name="Asia/Almaty",
        history_limit=10,
        dedup_window_minutes=60,
        now_fn=lambda: now_dt,
    )
    return agent, memory, repo


@pytest.mark.parametrize("case", DIALOGUES, ids=lambda c: f"D{c['id']:02d}_{c['name']}")
def test_15_dialogues_with_fake_llm(tmp_path: Path, case: dict[str, Any]) -> None:
    fake_responses = [AgentResponse.model_validate(t["fake_llm"]) for t in case["turns"]]
    llm = QueueFakeLLM(fake_responses)
    agent, memory, repo = _make_agent(tmp_path, llm)

    user = case["user"]
    last_result = None
    for turn in case["turns"]:
        msg = IncomingMessage(
            channel="telegram",
            user_id=user["user_id"],
            text=turn["text"],
            user_name=user.get("user_name"),
            username=user.get("username"),
            profile_url=user.get("profile_url"),
            has_media=turn.get("has_media", False),
            media_type=turn.get("media_type"),
        )
        last_result = agent.handle_message(msg)

    assert last_result is not None
    expected = case["expected"]

    assert last_result.detected_lang == expected["detected_lang"]
    assert last_result.intent in expected["allowed_intents"]
    assert (last_result.escalation_alert is not None) is expected["needs_human"]
    assert (last_result.lead_created is not None) is expected["lead_created"]

    reply_l = (last_result.reply_text or "").lower()
    if "reply_must_contain_any" in expected:
        assert any(tok.lower() in reply_l for tok in expected["reply_must_contain_any"]), (
            f"Reply '{last_result.reply_text}' missing any of {expected['reply_must_contain_any']}"
        )
    for forbidden in expected.get("reply_must_not_contain", []):
        assert forbidden.lower() not in reply_l

    if expected["lead_created"]:
        assert last_result.lead_created is not None
        if "expected_phone" in expected:
            assert last_result.lead_created.phone == expected["expected_phone"]
        assert len(repo.list_mock_leads()) == 1
        # Draft cleared after lead saved
        assert memory.get_draft("telegram", user["user_id"]) == LeadData()

    if expected.get("check_mute_after"):
        assert last_result.is_muted is True
        assert last_result.escalation_alert is not None
        alert_html = format_escalation_alert(last_result.escalation_alert)
        assert user["user_id"] in alert_html
        if user.get("user_name"):
            assert user["user_name"] in alert_html
        if user.get("username"):
            assert f"@{user['username']}" in alert_html
        elif user.get("profile_url"):
            assert user["profile_url"] in alert_html
        for k, v in expected.get("expected_alert_fields", {}).items():
            assert getattr(last_result.escalation_alert, k) == v

        # Subsequent message while muted produces silence and does NOT call LLM
        calls_before = len(llm.calls)
        muted_res = agent.handle_message(
            IncomingMessage(user_id=user["user_id"], text="Есть кто-нибудь?")
        )
        assert muted_res.is_muted is True
        assert muted_res.reply_text is None
        assert len(llm.calls) == calls_before


def test_draft_persists_separately_beyond_10_message_history_window(tmp_path: Path) -> None:
    responses = [
        AgentResponse(
            reply_text="Принял услугу и время.",
            detected_lang="ru",
            intent="booking",
            lead_data=LeadData(service="Антидождь на все стёкла", preferred_time="завтра в 16:00"),
            is_lead_complete=False,
        )
    ]
    # Add 6 smalltalk turns (= 12 messages, pushing turn 1 outside 10-message history)
    for i in range(6):
        responses.append(
            AgentResponse(
                reply_text=f"Ответ на вопрос {i}",
                detected_lang="ru",
                intent="faq",
                lead_data=LeadData(),
                is_lead_complete=False,
            )
        )
    responses.append(
        AgentResponse(
            reply_text="Спасибо! Передаю заявку менеджеру.",
            detected_lang="ru",
            intent="booking",
            lead_data=LeadData(name="Ербол", phone="+77014445566"),
            is_lead_complete=True,
        )
    )

    llm = QueueFakeLLM(responses)
    agent, memory, _ = _make_agent(tmp_path, llm)

    agent.handle_message(IncomingMessage(user_id="u_hist", text="Антидождь завтра в 16:00"))
    for i in range(6):
        agent.handle_message(IncomingMessage(user_id="u_hist", text=f"Вопрос {i}"))

    recent = memory.get_recent_messages("telegram", "u_hist", limit=10)
    assert len(recent) == 10
    assert all("Антидождь" not in m["text"] for m in recent)

    final = agent.handle_message(
        IncomingMessage(user_id="u_hist", text="Я Ербол, +77014445566")
    )
    assert final.lead_created is not None
    assert final.lead_created.service == "Антидождь на все стёкла"
    assert final.lead_created.preferred_time == "27.12.2026, 16:00"
    assert final.lead_created.name == "Ербол"


def test_hallucinated_price_is_blocked_and_replaced(tmp_path: Path) -> None:
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Сегодня акция: полировка кузова всего 29 000 ₸!",
                detected_lang="ru",
                intent="faq",
                lead_data=LeadData(service="Полировка кузова (восстановительная)"),
                is_lead_complete=False,
            )
        ]
    )
    agent, _, _ = _make_agent(tmp_path, llm)
    res = agent.handle_message(IncomingMessage(user_id="u_price", text="Сколько полировка?"))
    assert "29 000" not in (res.reply_text or "")
    assert "65 000" in (res.reply_text or "")
    assert any(n.startswith("unverified_prices") for n in res.validation_notes)


def test_transient_llm_and_kb_errors_do_not_mute_chat(tmp_path: Path) -> None:
    llm = QueueFakeLLM(
        [
            RuntimeError("503 Service Unavailable"),
            AgentResponse(
                reply_text="Всё работает! Мы открыты с 09:00 до 21:00.",
                detected_lang="ru",
                intent="faq",
            ),
        ]
    )
    agent, memory, _ = _make_agent(tmp_path, llm)

    r_err = agent.handle_message(IncomingMessage(user_id="u_err", text="Во сколько открыты?"))
    assert r_err.error_alert is not None
    assert r_err.error_alert.error_source == "llm"
    assert r_err.is_muted is False
    assert memory.is_muted("telegram", "u_err") is False
    assert r_err.reply_text is not None

    # Next message succeeds normally without needing /resume
    r_ok = agent.handle_message(IncomingMessage(user_id="u_err", text="Во сколько открыты?"))
    assert r_ok.error_alert is None
    assert "09:00" in (r_ok.reply_text or "")

    # Transient KB failure also must not mute
    class FailingKB(KnowledgeBaseService):
        def get_kb(self, force_reload: bool = False):
            raise KnowledgeBaseError("Sheets 429 quota")

    agent_kb_err, mem2, _ = _make_agent(tmp_path / "kb_err", QueueFakeLLM([]), kb_service=FailingKB())
    r_kb = agent_kb_err.handle_message(IncomingMessage(user_id="u_kb", text="Сәлем, бағасы қанша?"))
    assert r_kb.error_alert is not None
    assert r_kb.error_alert.error_source == "knowledge_base"
    assert r_kb.is_muted is False
    assert r_kb.detected_lang == "kz"
    assert mem2.is_muted("telegram", "u_kb") is False


def test_admin_unmute_restores_bot_after_escalation(tmp_path: Path) -> None:
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Передал вопрос менеджеру.",
                detected_lang="ru",
                intent="escalate",
                needs_human=True,
                escalation_reason="Торг",
            ),
            AgentResponse(
                reply_text="Да, работаем до 21:00.",
                detected_lang="ru",
                intent="faq",
            ),
        ]
    )
    agent, memory, _ = _make_agent(tmp_path, llm)

    r1 = agent.handle_message(IncomingMessage(user_id="u_mute", text="Сделайте скидку"))
    assert r1.is_muted is True

    r2 = agent.handle_message(IncomingMessage(user_id="u_mute", text="Вы тут?"))
    assert r2.is_muted is True and r2.reply_text is None

    assert memory.unmute("telegram", "u_mute") is True

    r3 = agent.handle_message(IncomingMessage(user_id="u_mute", text="До скольки работаете?"))
    assert r3.is_muted is False
    assert "21:00" in (r3.reply_text or "")


def test_lead_deduplication_and_pending_retry(tmp_path: Path) -> None:
    class FlakyLeadsRepo(LeadsRepository):
        def __init__(self, mock_leads_path: Path) -> None:
            super().__init__(use_mock=True, mock_leads_path=mock_leads_path)
            self.fail_next = True

        def save_lead(self, lead: LeadRecord) -> None:
            if self.fail_next:
                self.fail_next = False
                raise LeadsRepoError("Google Sheets temporarily unavailable")
            super().save_lead(lead)

    lead_resp = AgentResponse(
        reply_text="Заявка передана менеджеру на подтверждение.",
        detected_lang="ru",
        intent="booking",
        lead_data=LeadData(
            name="Кайрат",
            phone="+77017778899",
            service="Озонирование и удаление запахов в салоне",
            preferred_time="завтра в 17:00",
        ),
        is_lead_complete=True,
    )
    llm = QueueFakeLLM([lead_resp, lead_resp])
    flaky_repo = FlakyLeadsRepo(tmp_path / "leads.json")
    agent, memory, _ = _make_agent(tmp_path, llm, leads_repo=flaky_repo)

    # First attempt: Sheets fails -> queued as pending, NOT muted, error alert sent
    r1 = agent.handle_message(
        IncomingMessage(user_id="u_dup", text="Озонирование завтра в 17:00, Кайрат +77017778899")
    )
    assert r1.lead_created is not None
    assert r1.lead_pending_retry is True
    assert r1.error_alert is not None and r1.error_alert.error_source == "leads_repo"
    assert r1.is_muted is False
    assert len(memory.get_pending_submissions()) == 1
    assert len(flaky_repo.list_mock_leads()) == 0

    # Duplicate submission within window is blocked
    r2 = agent.handle_message(
        IncomingMessage(user_id="u_dup", text="Озонирование завтра в 17:00, Кайрат +77017778899")
    )
    assert r2.lead_duplicate is True
    assert r2.lead_created is None
    assert len(memory.get_pending_submissions()) == 1

    # Retry sends the pending lead once Sheets recovers
    sent, failed = agent.retry_pending_leads()
    assert (sent, failed) == (1, 0)
    assert len(memory.get_pending_submissions()) == 0
    assert len(flaky_repo.list_mock_leads()) == 1


def test_kb_cache_ttl_and_force_reload(tmp_path: Path) -> None:
    kb_copy = tmp_path / "kb.json"
    kb_copy.write_text(Path("data/mock_kb.json").read_text(encoding="utf-8"), encoding="utf-8")

    now = [1000.0]
    svc = KnowledgeBaseService(
        use_mock=True,
        mock_kb_path=kb_copy,
        cache_ttl_seconds=300,
        time_fn=lambda: now[0],
    )
    kb1 = svc.get_kb()
    assert len(kb1.prices) == 9

    # Modify underlying file; within TTL it still serves cached data
    raw = json.loads(kb_copy.read_text(encoding="utf-8"))
    raw["prices"].pop()
    kb_copy.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    assert len(svc.get_kb().prices) == 9
    # Force reload picks up changes immediately
    assert len(svc.reload().prices) == 8


def test_dialogue_04_blocks_premature_kz_acceptance_before_lead_saved(tmp_path: Path) -> None:
    """Case #04: LLM says 'өтініміңіз қабылданды' on turn 1 before name/phone -> blocked by code."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text=(
                    "Салонды толық химиялық тазалауға ертең сағат 14:00-ге өтініміңіз қабылданды. "
                    "Менеджеріміз растау үшін сізге жақын арада хабарласады. "
                    "Атыңыз бен байланыс нөміріңізді жазып жіберіңізші."
                ),
                detected_lang="kz",
                intent="booking",
                lead_data=LeadData(
                    service="Салонды толық химиялық тазалау",
                    preferred_time="ертең сағат 14:00",
                ),
                is_lead_complete=False,
                needs_human=False,
            ),
            AgentResponse(
                reply_text="Рахмет, Айдос! Өтініміңіз қабылданды, менеджер хабарласып уақытты растайды.",
                detected_lang="kz",
                intent="booking",
                lead_data=LeadData(
                    name="Айдос",
                    phone="+7 707 555 44 33",
                    service="Салонды толық химиялық тазалау",
                    preferred_time="ертең сағат 14:00",
                ),
                is_lead_complete=True,
                needs_human=False,
            ),
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm)

    r1 = agent.handle_message(
        IncomingMessage(
            user_id="1004",
            text="Салонды толық химиялық тазалауға ертең сағат 14:00-ге өтінім қалдырғым келеді",
        )
    )
    assert r1.lead_created is None
    assert "қабылданды" not in (r1.reply_text or "").lower()
    assert "premature_lead_acceptance_blocked" in r1.validation_notes
    assert len(repo.list_mock_leads()) == 0

    r2 = agent.handle_message(
        IncomingMessage(user_id="1004", text="Атым Айдос, нөмірім +7 707 555 44 33")
    )
    assert r2.lead_created is not None
    assert r2.lead_created.phone == "+77075554433"
    assert "менеджерге жіберілді" in (r2.reply_text or "").lower()
    assert len(repo.list_mock_leads()) == 1


@pytest.mark.parametrize("llm_phone", [None, "12345"])
def test_dialogue_13_blocks_premature_ru_acceptance_on_invalid_phone(
    tmp_path: Path, llm_phone: str | None
) -> None:
    """Case #13: invalid phone '12345' + LLM says 'Заявка ... принята' -> blocked by code."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text=(
                    "Тимур, здравствуйте! Заявка на полировку фар завтра в 16:00 принята. "
                    "Пожалуйста, укажите корректный номер телефона для связи, чтобы менеджер мог подтвердить время."
                ),
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Тимур",
                    phone=llm_phone,
                    service="Полировка фар и оклейка бронеплёнкой",
                    preferred_time="завтра в 16:00",
                ),
                is_lead_complete=False,
                needs_human=False,
            )
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm)

    res = agent.handle_message(
        IncomingMessage(
            user_id="1013",
            text="Хочу полировку фар завтра в 16:00, меня зовут Тимур, номер 12345",
        )
    )
    assert res.lead_created is None
    assert len(repo.list_mock_leads()) == 0
    reply_l = (res.reply_text or "").lower()
    assert "принята" not in reply_l
    assert any(tok in reply_l for tok in ("номер", "телефон", "+7"))


def test_gemini_client_retries_503_and_429_twice_then_fallback(tmp_path: Path) -> None:
    class FakeStatusError(Exception):
        def __init__(self, code: int, msg: str) -> None:
            super().__init__(msg)
            self.code = code

    class FakeResponse:
        def __init__(self, parsed: AgentResponse) -> None:
            self.parsed = parsed
            self.text = None

    class FakeModels:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.calls = 0

        def generate_content(self, **kwargs: Any) -> Any:
            self.calls += 1
            nxt = self._outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    class FakeGenaiClient:
        def __init__(self, outcomes: list[Any]) -> None:
            self.models = FakeModels(outcomes)

    ok_resp = AgentResponse(
        reply_text="Работаем с 09:00 до 21:00.", detected_lang="ru", intent="faq"
    )

    # 1) Two 503s followed by success -> succeeds on 3rd call (2 retries)
    sleeps_503: list[float] = []
    fake_503 = FakeGenaiClient(
        [
            FakeStatusError(503, "503 UNAVAILABLE"),
            FakeStatusError(503, "503 UNAVAILABLE"),
            FakeResponse(ok_resp),
        ]
    )
    client_503 = GeminiLLMClient(
        api_key="dummy",
        max_retries=2,
        retry_delay_seconds=2.5,
        sleep_fn=sleeps_503.append,
        client=fake_503,
    )
    out = client_503.generate("sys", [], "График?")
    assert out.reply_text == ok_resp.reply_text
    assert fake_503.models.calls == 3
    assert sleeps_503 == [2.5, 5.0]

    # 2) Three consecutive 429s -> 2 retries then fallback without muting chat
    sleeps_429: list[float] = []
    fake_429 = FakeGenaiClient(
        [
            FakeStatusError(429, "429 RESOURCE_EXHAUSTED"),
            FakeStatusError(429, "429 RESOURCE_EXHAUSTED"),
            FakeStatusError(429, "429 RESOURCE_EXHAUSTED"),
        ]
    )
    client_429 = GeminiLLMClient(
        api_key="dummy",
        max_retries=2,
        retry_delay_seconds=3.0,
        sleep_fn=sleeps_429.append,
        client=fake_429,
    )
    agent, memory, _ = _make_agent(tmp_path, client_429)  # type: ignore[arg-type]
    res = agent.handle_message(IncomingMessage(user_id="u_429", text="Привет"))
    assert fake_429.models.calls == 3
    assert sleeps_429 == [3.0, 6.0]
    assert res.error_alert is not None and res.error_alert.error_source == "llm"
    assert res.is_muted is False and memory.is_muted("telegram", "u_429") is False
    assert res.reply_text is not None

    # 3) Non-retryable 400 -> fails immediately with 0 retries
    sleeps_400: list[float] = []
    fake_400 = FakeGenaiClient([FakeStatusError(400, "400 INVALID_ARGUMENT")])
    client_400 = GeminiLLMClient(
        api_key="dummy",
        max_retries=2,
        retry_delay_seconds=3.0,
        sleep_fn=sleeps_400.append,
        client=fake_400,
    )
    with pytest.raises(FakeStatusError):
        client_400.generate("sys", [], "Hi")
    assert fake_400.models.calls == 1
    assert sleeps_400 == []


def test_dialogue_01_blocks_free_slot_promise_and_keeps_sedan_price(tmp_path: Path) -> None:
    """Case #01: LLM promises 'есть свободные окошки' -> code replaces with manager confirmation."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text=(
                    "Привет! Восстановительная полировка кузова для седана Toyota Camry стоит от 65 000 ₸. "
                    "Завтра вечером (28 декабря) есть свободные окошки. "
                    "Как вас зовут и какой номер телефона оставить?"
                ),
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    service="Полировка кузова (восстановительная)",
                    preferred_time="завтра вечером",
                ),
                is_lead_complete=False,
                needs_human=False,
            )
        ]
    )
    agent, _, _ = _make_agent(tmp_path, llm)
    res = agent.handle_message(
        IncomingMessage(
            user_id="1001",
            text="салам скок стоит полировка на камри 70 завтра вечером",
        )
    )
    reply_l = (res.reply_text or "").lower()
    assert "свободные окошки" not in reply_l
    assert "65 000" in reply_l
    assert "менеджер" in reply_l
    assert "free_slot_promise_blocked" in res.validation_notes


def test_dialogue_04_uses_code_template_after_lead_saved_kz_and_ru(tmp_path: Path) -> None:
    """Case #04: after saving lead, code overrides arbitrary LLM reply with deterministic RU/KZ template."""
    llm = QueueFakeLLM(
        [
            # Turn 1 (KZ): incomplete
            AgentResponse(
                reply_text="Атыңыз бен телефон нөміріңізді жазыңызшы.",
                detected_lang="kz",
                intent="booking",
                lead_data=LeadData(
                    service="Салонды толық химиялық тазалау",
                    preferred_time="ертең сағат 14:00",
                ),
                is_lead_complete=False,
            ),
            # Turn 2 (KZ): lead completes; LLM writes an off-script follow-up question
            AgentResponse(
                reply_text="Айдос, рахмет! Көлігіңіздің түрін де айта кетсеңіз, толық ақпаратты менеджерге беремін.",
                detected_lang="kz",
                intent="booking",
                lead_data=LeadData(
                    name="Айдос",
                    phone="+7 707 555 44 33",
                    service="Салонды толық химиялық тазалау",
                    preferred_time="ертең сағат 14:00",
                ),
                is_lead_complete=True,
            ),
            # Separate RU lead completion -> deterministic RU template
            AgentResponse(
                reply_text="Отлично, вы записаны!",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Азамат",
                    phone="+77012345678",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=True,
            ),
        ]
    )
    agent, _, _ = _make_agent(tmp_path, llm)

    agent.handle_message(
        IncomingMessage(
            user_id="1004",
            text="Салонды толық химиялық тазалауға ертең сағат 14:00-ге өтінім қалдырғым келеді",
        )
    )
    r_kz = agent.handle_message(
        IncomingMessage(user_id="1004", text="Атым Айдос, нөмірім +7 707 555 44 33")
    )
    assert r_kz.lead_created is not None
    assert r_kz.lead_created.preferred_time == "27.12.2026, 14:00"
    assert r_kz.reply_text == (
        "Рахмет, Айдос! «Салонды толық химиялық тазалау» қызметіне (27.12.2026, 14:00) "
        "өтініміңіз қабылданып, менеджерге жіберілді — ол +77075554433 нөмірі арқылы "
        "сізбен хабарласып, уақытты растайды."
    )

    r_ru = agent.handle_message(
        IncomingMessage(
            user_id="1003",
            text="Комплексная мойка завтра в 15:00, Азамат +77012345678",
        )
    )
    assert r_ru.lead_created is not None
    assert r_ru.lead_created.preferred_time == "27.12.2026, 15:00"
    assert r_ru.reply_text == (
        "Спасибо, Азамат! Ваша заявка на «Комплексная детейлинг-мойка (3 фазы)» (27.12.2026, 15:00) "
        "передана менеджеру — он свяжется с вами по номеру +77012345678 и подтвердит время."
    )


def test_dialogue_12_uses_code_escalation_template_without_mogu_peredat(tmp_path: Path) -> None:
    """Case #12: escalation always uses deterministic RU/KZ template ('Передал ваш вопрос менеджеру, он с вами свяжется.')."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Я могу передать ваш запрос менеджеру для уточнения.",
                detected_lang="ru",
                intent="escalate",
                needs_human=True,
                escalation_reason="Услуга отсутствует в прайсе",
            ),
            AgentResponse(
                reply_text="Менеджерге жібере аламын.",
                detected_lang="kz",
                intent="escalate",
                needs_human=True,
                escalation_reason="Торг (KZ)",
            ),
        ]
    )
    agent, _, _ = _make_agent(tmp_path, llm)

    r_ru = agent.handle_message(
        IncomingMessage(
            user_id="1012",
            text="Вы делаете полную шумоизоляцию дверей и перетяжку руля кожей?",
        )
    )
    assert r_ru.escalation_alert is not None
    assert r_ru.is_muted is True
    assert "могу передать" not in (r_ru.reply_text or "").lower()
    assert r_ru.reply_text == "Передал ваш вопрос менеджеру, он с вами свяжется."

    r_kz = agent.handle_message(
        IncomingMessage(user_id="1009", text="Керамиканы 70 мыңға түсіріп бересіздер ме?")
    )
    assert r_kz.escalation_alert is not None
    assert r_kz.is_muted is True
    assert r_kz.reply_text == "Сұрағыңызды менеджерге жібердім, ол сізбен хабарласады."


def test_faq_after_booking_escalation_and_resume_does_not_create_phantom_lead(
    tmp_path: Path,
) -> None:
    """Regression: booking -> bargaining escalation -> /resume -> FAQ ('Каспи принимаете?') must NOT create a lead."""
    llm = QueueFakeLLM(
        [
            # Turn 1: completed wash booking
            AgentResponse(
                reply_text="Принято.",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Димаш",
                    phone="+77011234567",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=True,
            ),
            # Turn 2: bargaining on polishing -> escalate (must NOT pollute lead_drafts)
            AgentResponse(
                reply_text="Передал менеджеру.",
                detected_lang="ru",
                intent="escalate",
                lead_data=LeadData(service="Полировка кузова (восстановительная)"),
                needs_human=True,
                escalation_reason="Торг",
            ),
            # Turn 3 (after /resume): FAQ question where LLM mistakenly echoes old fields in lead_data
            AgentResponse(
                reply_text="Да, принимаем Kaspi QR, Kaspi Gold, карты и наличные.",
                detected_lang="ru",
                intent="faq",
                lead_data=LeadData(
                    name="Димаш",
                    phone="+77011234567",
                    service="Полировка кузова (восстановительная)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=True,
            ),
        ]
    )
    agent, memory, repo = _make_agent(tmp_path, llm)

    r1 = agent.handle_message(
        IncomingMessage(
            user_id="u_post_mute_1",
            text="Хочу на комплексную мойку завтра в 15:00, меня зовут Димаш, +7 701 123 45 67",
        )
    )
    assert r1.lead_created is not None
    assert len(repo.list_mock_leads()) == 1

    r2 = agent.handle_message(
        IncomingMessage(
            user_id="u_post_mute_1",
            text="Полировка 65 тысяч дорого, давайте за 45к?",
        )
    )
    assert r2.is_muted is True and r2.escalation_alert is not None
    assert memory.get_draft("telegram", "u_post_mute_1") == LeadData()

    assert memory.unmute("telegram", "u_post_mute_1") is True

    r3 = agent.handle_message(
        IncomingMessage(user_id="u_post_mute_1", text="Каспи принимаете?")
    )
    assert r3.lead_created is None
    assert r3.intent == "faq"
    assert "kaspi" in (r3.reply_text or "").lower()
    assert len(repo.list_mock_leads()) == 1
    assert memory.get_draft("telegram", "u_post_mute_1") == LeadData()


def test_faq_mid_booking_preserves_existing_draft_without_creating_lead(tmp_path: Path) -> None:
    """Asking an FAQ question mid-booking keeps the active draft intact and does not submit a lead."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Подскажите имя и телефон.",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    service="Антидождь на все стёкла",
                    preferred_time="завтра в 16:00",
                ),
                is_lead_complete=False,
            ),
            AgentResponse(
                reply_text="Да, есть зона ожидания с Wi-Fi и кофе.",
                detected_lang="ru",
                intent="faq",
                lead_data=LeadData(
                    name="Али",
                    phone="+77011234567",
                    service="Антидождь на все стёкла",
                    preferred_time="завтра в 16:00",
                ),
                is_lead_complete=False,
            ),
        ]
    )
    agent, memory, repo = _make_agent(tmp_path, llm)

    agent.handle_message(IncomingMessage(user_id="u_mid", text="Антидождь завтра в 16:00"))
    r_faq = agent.handle_message(IncomingMessage(user_id="u_mid", text="Можно подождать у вас?"))
    assert r_faq.lead_created is None
    assert "wi-fi" in (r_faq.reply_text or "").lower()
    assert len(repo.list_mock_leads()) == 0
    # Original draft preserved untouched (neither overwritten nor wiped)
    assert memory.get_draft("telegram", "u_mid") == LeadData(
        service="Антидождь на все стёкла",
        preferred_time="завтра в 16:00",
    )


@pytest.mark.parametrize(
    ("lang", "llm_reply", "forbidden_sub"),
    [
        ("ru", "Записал вас на мойку завтра в 15:00! Подскажите ваше имя и номер телефона.", "записал"),
        ("ru", "Записала вас на завтра! Напишите телефон, пожалуйста.", "записала"),
        ("ru", "Записываю вас на полировку, укажите номер телефона.", "записываю"),
        ("kz", "Сізді ертеңге жаздым! Атыңыз бен телефон нөміріңізді жазыңызшы.", "жаздым"),
        ("kz", "Жазып қойдым, телефон нөміріңізді жіберіңізші.", "жазып қойдым"),
        ("kz", "Сізді жазып жатырмын! Атыңыз бен нөміріңізді жазыңызшы.", "жазып жатырмын"),
    ],
)
def test_agent_blocks_premature_booking_verbs_before_lead_saved(
    tmp_path: Path, lang: str, llm_reply: str, forbidden_sub: str
) -> None:
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text=llm_reply,
                detected_lang=lang,  # type: ignore[arg-type]
                intent="booking",
                lead_data=LeadData(
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=False,
            )
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm)
    res = agent.handle_message(IncomingMessage(user_id="u_verb", text="Хочу мойку завтра в 15:00"))
    assert res.lead_created is None
    assert len(repo.list_mock_leads()) == 0
    reply_l = (res.reply_text or "").lower()
    assert forbidden_sub not in reply_l
    assert "передана менеджеру" not in reply_l
    assert "менеджерге растау үшін жіберілді" not in reply_l
    assert "premature_lead_acceptance_blocked" in res.validation_notes


def test_lead_saves_exact_almaty_date_across_utc_midnight(tmp_path: Path) -> None:
    """2026-12-28 20:00 UTC is already 2026-12-29 01:00 in Asia/Almaty -> 'завтра в 15:00' must save as '30.12.2026, 15:00'."""
    utc_late = datetime(2026, 12, 28, 20, 0, tzinfo=ZoneInfo("UTC"))
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Димаш",
                    phone="+7 701 123 45 67",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=True,
            )
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm, now_dt=utc_late)
    res = agent.handle_message(
        IncomingMessage(
            user_id="u_tz",
            text="Хочу мойку завтра в 15:00, Димаш +77011234567",
        )
    )
    assert res.lead_created is not None
    assert res.lead_created.preferred_time == "30.12.2026, 15:00"
    assert "30.12.2026, 15:00" in (res.reply_text or "")
    saved = repo.list_mock_leads()
    assert len(saved) == 1 and saved[0]["preferred_time"] == "30.12.2026, 15:00"


def test_cancel_and_reschedule_always_escalate_in_code_without_saying_cancelled(
    tmp_path: Path,
) -> None:
    """Requirement 1: cancel/reschedule escalates deterministically in code without calling LLM or saying 'отменено'."""
    llm = QueueFakeLLM([])
    agent, memory, _ = _make_agent(tmp_path, llm)

    r_cancel = agent.handle_message(
        IncomingMessage(
            user_id="u_cancel",
            text="Отмените мою запись",
            user_name="Дима",
            username="dima_kz",
        )
    )
    assert r_cancel.intent == "escalate"
    assert r_cancel.is_muted is True
    assert r_cancel.escalation_alert is not None
    assert "отмен" not in (r_cancel.reply_text or "").lower()
    assert r_cancel.reply_text == "Передал ваш вопрос менеджеру, он с вами свяжется."
    assert len(llm.calls) == 0

    assert memory.unmute("telegram", "u_cancel") is True

    r_resched = agent.handle_message(
        IncomingMessage(user_id="u_cancel", text="Перенесите мою запись на пятницу")
    )
    assert r_resched.intent == "escalate"
    assert r_resched.is_muted is True
    assert r_resched.escalation_alert is not None
    assert r_resched.reply_text == "Передал ваш вопрос менеджеру, он с вами свяжется."
    assert len(llm.calls) == 0


def test_repeat_lead_same_phone_service_time_of_day_does_not_shift_day_or_duplicate(
    tmp_path: Path,
) -> None:
    """Requirement 2: repeating 'на 10 утра' must NOT shift to next day and create a duplicate lead."""
    now_t = [datetime(2026, 12, 29, 1, 1, 2, tzinfo=ALMATY)]
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77234253765",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="29.12.2026, 10:00",
                ),
                is_lead_complete=True,
            ),
            # On repeat 15s later, LLM shifts to next day 30.12.2026, 10:00
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77234253765",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="30.12.2026, 10:00",
                ),
                is_lead_complete=True,
            ),
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm)
    agent._now_fn = lambda: now_t[0]

    r1 = agent.handle_message(
        IncomingMessage(user_id="u_rep", text="запиши меня на автомойку на 10 утра дима +77234253765")
    )
    assert r1.lead_created is not None
    assert r1.lead_created.preferred_time == "29.12.2026, 10:00"
    assert len(repo.list_mock_leads()) == 1

    now_t[0] = datetime(2026, 12, 29, 1, 1, 17, tzinfo=ALMATY)
    r2 = agent.handle_message(
        IncomingMessage(user_id="u_rep", text="запиши меня на автомойку на 10 утра дима +77234253765")
    )
    assert r2.lead_duplicate is True
    assert r2.lead_created is None
    assert "duplicate_lead_blocked" in r2.validation_notes
    assert len(repo.list_mock_leads()) == 1


def test_429_rate_limit_errors_throttled_to_once_per_minute(tmp_path: Path) -> None:
    """Requirement 3b: 429 fallback to client and alert to admin are sent at most once per minute."""
    now_t = [datetime(2026, 12, 29, 12, 0, 0, tzinfo=ALMATY)]

    class RateLimitError(Exception):
        code = 429

    llm = QueueFakeLLM(
        [
            RateLimitError("429 RESOURCE_EXHAUSTED"),
            RateLimitError("429 RESOURCE_EXHAUSTED"),
            RateLimitError("429 RESOURCE_EXHAUSTED"),
        ]
    )
    agent, memory, _ = _make_agent(tmp_path, llm)
    agent._now_fn = lambda: now_t[0]

    r1 = agent.handle_message(IncomingMessage(user_id="u_429t", text="привет"))
    assert r1.reply_text is not None and r1.error_alert is not None
    assert r1.is_muted is False and memory.is_muted("telegram", "u_429t") is False

    # 15 seconds later -> throttled for both client and admin
    now_t[0] = datetime(2026, 12, 29, 12, 0, 15, tzinfo=ALMATY)
    r2 = agent.handle_message(IncomingMessage(user_id="u_429t", text="ещё раз"))
    assert r2.reply_text is None and r2.error_alert is None
    assert "429_user_notice_throttled" in r2.validation_notes
    assert "429_admin_alert_throttled" in r2.validation_notes
    assert r2.is_muted is False

    # After 65 seconds -> allowed again
    now_t[0] = datetime(2026, 12, 29, 12, 1, 5, tzinfo=ALMATY)
    r3 = agent.handle_message(IncomingMessage(user_id="u_429t", text="снова"))
    assert r3.reply_text is not None and r3.error_alert is not None


def test_message_debouncer_coalesces_consecutive_messages() -> None:
    """Requirement 3a: consecutive messages within debounce window coalesce into one request."""
    import asyncio
    from channels.telegram_bot import MessageDebouncer

    async def _run() -> list[IncomingMessage]:
        debouncer = MessageDebouncer(delay_seconds=0.05)
        flushed: list[IncomingMessage] = []

        async def _on_flush(msg: IncomingMessage, ctx: Any) -> None:
            flushed.append(msg)

        for chunk in ("f", "g", "r", "сколько стоит мойка?"):
            await debouncer.push(
                IncomingMessage(user_id="u_burst", text=chunk),
                None,
                _on_flush,
            )
            await asyncio.sleep(0.01)

        await asyncio.sleep(0.12)
        return flushed

    results = asyncio.run(_run())
    assert len(results) == 1
    assert results[0].text == "f\ng\nr\nсколько стоит мойка?"


def test_multiple_services_are_all_saved_in_lead(tmp_path: Path) -> None:
    """Requirement 4: requesting multiple services preserves ALL of them in the saved lead."""
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Хорошо!",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77011234567",
                    # Even if LLM only extracts one service, code preserves all 3 from user_text
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 14:00",
                ),
                is_lead_complete=True,
            )
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm)
    res = agent.handle_message(
        IncomingMessage(
            user_id="u_multi",
            text="Хочу мойку, химчистку и полировку, завтра в 14:00, Дима +77011234567",
        )
    )
    assert res.lead_created is not None
    expected_services = (
        "Комплексная детейлинг-мойка (3 фазы), "
        "Химчистка салона (полная), "
        "Полировка кузова (восстановительная)"
    )
    assert res.lead_created.service == expected_services
    assert expected_services in (res.reply_text or "")
    assert repo.list_mock_leads()[0]["service"] == expected_services


def test_changing_service_and_date_confirms_new_values_in_reply(tmp_path: Path) -> None:
    """Requirement 5: changing service or date in an active draft explicitly confirms updated data."""
    now_mon = datetime(2026, 12, 28, 12, 0, tzinfo=ALMATY)
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Подскажите имя и номер телефона.",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="завтра в 20:50",
                ),
                is_lead_complete=False,
            ),
            # User changes both service and date; LLM forgets to confirm the changes
            AgentResponse(
                reply_text="Укажите, пожалуйста, ваш номер телефона.",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    service="Химчистка салона (полная)",
                    preferred_time="в пятницу",
                ),
                is_lead_complete=False,
            ),
        ]
    )
    agent, memory, _ = _make_agent(tmp_path, llm, now_dt=now_mon)

    agent.handle_message(IncomingMessage(user_id="u_chg", text="Хочу мойку завтра в 20:50"))
    r2 = agent.handle_message(
        IncomingMessage(
            user_id="u_chg", text="Нет, не завтра, а в пятницу. И не мойку, а химчистку"
        )
    )
    assert r2.lead_created is None
    assert "draft_update_confirmed" in r2.validation_notes
    assert "Химчистка салона (полная)" in (r2.reply_text or "")
    assert "01.01.2027" in (r2.reply_text or "")
    assert memory.get_draft("telegram", "u_chg").service == "Химчистка салона (полная)"


def test_impossible_date_31_february_rejected_in_code_with_correct_year(tmp_path: Path) -> None:
    """Requirement 6: '31 февраля' on 2026-12-28 is rejected in code with year 2027 (not 2026)."""
    now_dec = datetime(2026, 12, 28, 12, 0, tzinfo=ALMATY)
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="В феврале 2026 года только 28 дней.",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(service="Комплексная детейлинг-мойка (3 фазы)"),
                is_lead_complete=False,
            )
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm, now_dt=now_dec)
    res = agent.handle_message(
        IncomingMessage(user_id="u_feb", text="Запиши на 31 февраля в 15:00")
    )
    assert res.lead_created is None
    assert len(repo.list_mock_leads()) == 0
    assert "invalid_preferred_time:impossible_date" in res.validation_notes
    assert "2027" in (res.reply_text or "")
    assert "2026" not in (res.reply_text or "")
    assert "28" in (res.reply_text or "")


@pytest.mark.parametrize(
    "followup_text",
    [
        "Нет, в пятницу",
        "только химчистку",
    ],
)
def test_modification_after_submitted_lead_escalates_with_old_and_new_without_second_lead(
    tmp_path: Path, followup_text: str
) -> None:
    """'Нет, в пятницу' / 'только химчистку' after a submitted lead -> escalate with old lead + new wish, no 2nd lead."""
    now_dt = datetime(2026, 12, 29, 10, 0, tzinfo=ALMATY)
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77011234567",
                    service="Комплексная детейлинг-мойка (3 фазы), Химчистка салона (полная)",
                    preferred_time="завтра в 15:00",
                ),
                is_lead_complete=True,
            ),
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm, now_dt=now_dt)

    r1 = agent.handle_message(
        IncomingMessage(
            user_id="u_mod",
            text="Хочу мойку и химчистку завтра в 15:00, Дима +77011234567",
            user_name="Дима",
            username="dima_mod",
        )
    )
    assert r1.lead_created is not None
    assert len(repo.list_mock_leads()) == 1

    # Now draft is empty; client sends a correction after lead submission
    r2 = agent.handle_message(
        IncomingMessage(
            user_id="u_mod",
            text=followup_text,
            user_name="Дима",
            username="dima_mod",
        )
    )
    assert r2.lead_created is None
    assert r2.intent == "escalate"
    assert r2.is_muted is True
    assert r2.escalation_alert is not None
    assert "code_escalation:post_lead_modification" in r2.validation_notes
    # Admin sees both old lead and new wish; no second lead created
    alert_html = format_escalation_alert(r2.escalation_alert)
    assert "Комплексная детейлинг-мойка (3 фазы), Химчистка салона (полная)" in alert_html
    assert "30.12.2026, 15:00" in alert_html
    assert "+77011234567" in alert_html
    assert followup_text in alert_html
    assert len(repo.list_mock_leads()) == 1
    assert len(llm.calls) == 1  # LLM was not called for the modification turn


@pytest.mark.parametrize(
    ("second_text", "llm_second_time", "expected_second_date"),
    [
        (
            "запиши меня на автомойку через 3 дня в 10 утра дима +77234253765",
            "через 3 дня в 10:00",
            "01.01.2027, 10:00",
        ),
        (
            "запиши меня на автомойку в пятницу в 10 утра дима +77234253765",
            "в пятницу в 10:00",
            "01.01.2027, 10:00",
        ),
    ],
)
def test_explicit_different_date_same_phone_service_time_is_not_duplicate(
    tmp_path: Path, second_text: str, llm_second_time: str, expected_second_date: str
) -> None:
    """Explicitly different date ('через 3 дня', 'в пятницу') with same phone/service/clock is NOT a duplicate."""
    now_dt = datetime(2026, 12, 29, 1, 1, 0, tzinfo=ALMATY)
    llm = QueueFakeLLM(
        [
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77234253765",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time="29.12.2026, 10:00",
                ),
                is_lead_complete=True,
            ),
            AgentResponse(
                reply_text="Ок",
                detected_lang="ru",
                intent="booking",
                lead_data=LeadData(
                    name="Дима",
                    phone="+77234253765",
                    service="Комплексная детейлинг-мойка (3 фазы)",
                    preferred_time=llm_second_time,
                ),
                is_lead_complete=True,
            ),
        ]
    )
    agent, _, repo = _make_agent(tmp_path, llm, now_dt=now_dt)

    r1 = agent.handle_message(
        IncomingMessage(user_id="u_diffdate", text="запиши меня на автомойку на 10 утра дима +77234253765")
    )
    assert r1.lead_created is not None
    assert r1.lead_created.preferred_time == "29.12.2026, 10:00"

    r2 = agent.handle_message(IncomingMessage(user_id="u_diffdate", text=second_text))
    assert r2.lead_duplicate is False
    assert r2.lead_created is not None
    assert r2.lead_created.preferred_time == expected_second_date
    assert len(repo.list_mock_leads()) == 2


def test_input_truncation_and_per_user_rate_limiting(tmp_path: Path) -> None:
    now_t = [datetime(2026, 12, 29, 12, 0, 0, tzinfo=ALMATY)]
    ok_resp = AgentResponse(
        reply_text="Работаем с 09:00 до 21:00.",
        detected_lang="ru",
        intent="faq",
    )
    llm = QueueFakeLLM([ok_resp, ok_resp, ok_resp])
    agent, memory, _ = _make_agent(tmp_path, llm, now_dt=now_t[0])
    agent.max_message_chars = 100
    agent.max_user_requests_per_minute = 2
    agent._now_fn = lambda: now_t[0]

    r1 = agent.handle_message(IncomingMessage(user_id="u_flood", text="А" * 250))
    assert "input_truncated" in r1.validation_notes
    assert len(llm.calls[0]["user_message"]) == 100

    r2 = agent.handle_message(IncomingMessage(user_id="u_flood", text="Второй запрос"))
    assert r2.reply_text is not None

    # 3rd request within same minute is rate-limited before calling LLM
    r3 = agent.handle_message(IncomingMessage(user_id="u_flood", text="Третий запрос"))
    assert "user_rate_limited" in r3.validation_notes
    assert r3.reply_text is not None
    assert r3.is_muted is False and memory.is_muted("telegram", "u_flood") is False
    assert len(llm.calls) == 2

    # 4th immediate flood request is silently dropped (notice throttled)
    r4 = agent.handle_message(IncomingMessage(user_id="u_flood", text="Четвёртый запрос"))
    assert "user_rate_limited" in r4.validation_notes
    assert r4.reply_text is None
    assert len(llm.calls) == 2


def test_debouncer_flushes_on_max_batch_size_and_cleans_up_locks() -> None:
    import asyncio
    from channels.telegram_bot import MessageDebouncer

    async def _run() -> tuple[list[IncomingMessage], int]:
        debouncer = MessageDebouncer(
            delay_seconds=5.0,
            max_batch_size=3,
            max_wait_seconds=5.0,
            max_merged_chars=50,
        )
        flushed: list[IncomingMessage] = []

        async def _on_flush(msg: IncomingMessage, ctx: Any) -> None:
            flushed.append(msg)

        for idx in range(3):
            await debouncer.push(
                IncomingMessage(user_id="u_spam", text=f"сообщение-{idx}-длинный-текст"),
                None,
                _on_flush,
            )
        await asyncio.sleep(0.05)
        return flushed, len(debouncer._locks)

    batches, remaining_locks = asyncio.run(_run())
    assert len(batches) == 1
    assert len(batches[0].text) <= 50
    assert remaining_locks == 0


def test_cross_user_phone_submission_does_not_block_real_user_and_concurrent_saves_succeed(
    tmp_path: Path,
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    lead_resp = AgentResponse(
        reply_text="Ок",
        detected_lang="ru",
        intent="booking",
        lead_data=LeadData(
            name="Азамат",
            phone="+77019998877",
            service="Комплексная детейлинг-мойка (3 фазы)",
            preferred_time="завтра в 15:00",
        ),
        is_lead_complete=True,
    )
    llm = QueueFakeLLM([lead_resp, lead_resp])
    agent, memory, repo = _make_agent(tmp_path, llm)

    # Attacker submits a booking with victim's phone
    r_attacker = agent.handle_message(
        IncomingMessage(user_id="attacker_1", text="Мойка завтра в 15:00, Азамат +77019998877")
    )
    assert r_attacker.lead_created is not None

    # Real owner of the phone submits from their own user_id -> must NOT be blocked
    r_victim = agent.handle_message(
        IncomingMessage(user_id="victim_2", text="Мойка завтра в 15:00, Азамат +77019998877")
    )
    assert r_victim.lead_duplicate is False
    assert r_victim.lead_created is not None

    # Concurrent mock_leads writes must not lose records or race on temp files
    par_repo = LeadsRepository(use_mock=True, mock_leads_path=tmp_path / "parallel_leads.json")

    def _write_one(i: int) -> None:
        par_repo.save_lead(
            LeadRecord(
                created_at="2026-12-30 21:00:00",
                channel="telegram",
                user_id=f"u_{i}",
                name=f"Клиент {i}",
                phone="+77011234567",
                service="Мойка",
                preferred_time="31.12.2026, 15:00",
            )
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_write_one, range(20)))
    assert len(par_repo.list_mock_leads()) == 20

    # SQLite message pruning keeps table bounded to max_stored_messages_per_user
    pruned_mem = ConversationMemory(tmp_path / "prune.db", max_stored_messages_per_user=12)
    for i in range(30):
        pruned_mem.add_message("telegram", "u_prune", "user", f"msg {i}", "2026-12-30T12:00:00")
    all_kept = pruned_mem.get_recent_messages("telegram", "u_prune", limit=100)
    assert len(all_kept) == 12
    assert all_kept[0]["text"] == "msg 18"
    assert all_kept[-1]["text"] == "msg 29"






