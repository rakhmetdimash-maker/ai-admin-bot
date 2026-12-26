#!/usr/bin/env python3
"""Terminal CLI for interactive testing, demo scenarios, and live 15-dialogue Gemini runs."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from channels.base import format_escalation_alert, format_lead_card  # noqa: E402
from config import load_settings  # noqa: E402
from core.agent import AdminAgent, GeminiLLMClient  # noqa: E402
from core.memory import ConversationMemory  # noqa: E402
from core.schemas import IncomingMessage  # noqa: E402
from services.knowledge_base import KnowledgeBaseService  # noqa: E402
from services.leads_repo import LeadsRepository  # noqa: E402

DIALOGUES_PATH = ROOT_DIR / "tests" / "dialogues.json"


def _build_live_agent(
    *,
    db_path: Path,
    leads_path: Path,
    model_override: str | None = None,
) -> tuple[AdminAgent, ConversationMemory, LeadsRepository, str]:
    settings = load_settings()
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY не задан. Добавьте его в .env или переменные окружения."
        )
    model = model_override or settings.gemini_model
    kb_service = KnowledgeBaseService(
        use_mock=settings.use_mock_sheets,
        mock_kb_path=settings.mock_kb_path,
        spreadsheet_id=settings.google_sheets_id,
        credentials_file=settings.google_credentials_file,
        cache_ttl_seconds=settings.kb_cache_ttl_seconds,
    )
    leads_repo = LeadsRepository(use_mock=True, mock_leads_path=leads_path)
    memory = ConversationMemory(db_path)
    llm_client = GeminiLLMClient(api_key=settings.gemini_api_key, model=model)
    agent = AdminAgent(
        llm_client=llm_client,
        kb_service=kb_service,
        leads_repo=leads_repo,
        memory=memory,
        timezone_name=settings.timezone_name,
        history_limit=settings.history_limit,
        dedup_window_minutes=settings.lead_dedup_window_minutes,
    )
    return agent, memory, leads_repo, model


def run_interactive(model_override: str | None = None) -> None:
    settings = load_settings()
    agent, memory, leads_repo, model = _build_live_agent(
        db_path=settings.sqlite_path,
        leads_path=settings.mock_leads_path,
        model_override=model_override,
    )
    user_id = "cli_user_1"
    print(f"=== AI Admin CLI (model={model}, tz={settings.timezone_name}) ===")
    print("Команды: /reload | /resume | /draft | /leads | /photo <текст> | /reset | /quit\n")

    while True:
        try:
            raw = input("Вы > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nВыход.")
            break

        if not raw:
            continue
        if raw in ("/quit", "/exit"):
            break
        if raw == "/reload":
            kb = agent.kb_service.reload()
            print(f"[SYSTEM] Кэш БЗ обновлён: {len(kb.prices)} услуг, {len(kb.faq)} FAQ.\n")
            continue
        if raw == "/resume":
            ok = memory.unmute("cli", user_id)
            print(f"[SYSTEM] Режим молчания снят: {ok}\n")
            continue
        if raw == "/draft":
            print(f"[DRAFT] {memory.get_draft('cli', user_id).model_dump()}\n")
            continue
        if raw == "/leads":
            print(f"[LEADS] {json.dumps(leads_repo.list_mock_leads(), ensure_ascii=False, indent=2)}\n")
            continue
        if raw == "/reset":
            memory.clear_draft("cli", user_id)
            memory.unmute("cli", user_id)
            print("[SYSTEM] Черновик очищен, пауза снята.\n")
            continue

        has_media = False
        media_type = None
        text = raw
        if raw.startswith("/photo"):
            has_media = True
            media_type = "фото"
            text = raw[len("/photo") :].strip() or "Сколько будет убрать эту царапину?"

        incoming = IncomingMessage(
            channel="cli",
            user_id=user_id,
            text=text,
            user_name="Тестовый Клиент",
            username="cli_tester",
            profile_url="https://t.me/cli_tester",
            has_media=has_media,
            media_type=media_type,
        )
        res = agent.handle_message(incoming)
        if res.is_muted and res.reply_text is None:
            print("[BOT МОЛЧИТ — чат передан менеджеру. Введите /resume для возврата]\n")
            continue

        print(f"Бот ({res.detected_lang} | {res.intent}) > {res.reply_text}")
        if res.validation_notes:
            print(f"  [GUARDS] {', '.join(res.validation_notes)}")
        if res.lead_created:
            print("  [ADMIN LEAD CARD]\n" + format_lead_card(res.lead_created, incoming=incoming))
        if res.escalation_alert:
            print("  [ADMIN ESCALATION]\n" + format_escalation_alert(res.escalation_alert))
        if res.error_alert:
            print(f"  [ADMIN ERROR] {res.error_alert.error_source}: {res.error_alert.error_detail}")
        print()


def _evaluate_dialogue(
    case: dict[str, Any], last_res: Any, muted_followup: Any | None
) -> list[str]:
    failures: list[str] = []
    expected = case["expected"]

    if last_res.error_alert is not None:
        failures.append(f"error_alert={last_res.error_alert.error_source}:{last_res.error_alert.error_detail}")
        return failures

    if last_res.detected_lang != expected["detected_lang"]:
        failures.append(f"lang={last_res.detected_lang} != {expected['detected_lang']}")

    if (last_res.escalation_alert is not None) != expected["needs_human"]:
        failures.append(
            f"needs_human={last_res.escalation_alert is not None} != {expected['needs_human']}"
        )

    if (last_res.lead_created is not None) != expected["lead_created"]:
        failures.append(
            f"lead_created={last_res.lead_created is not None} != {expected['lead_created']}"
        )

    reply_l = (last_res.reply_text or "").lower()
    if "reply_must_contain_any" in expected:
        if not any(tok.lower() in reply_l for tok in expected["reply_must_contain_any"]):
            failures.append(
                f"reply missing any of {expected['reply_must_contain_any']}"
            )
    for forbidden in expected.get("reply_must_not_contain", []):
        if forbidden.lower() in reply_l:
            failures.append(f"reply contained forbidden phrase '{forbidden}'")

    if expected.get("check_mute_after") and muted_followup is not None:
        if not (muted_followup.is_muted and muted_followup.reply_text is None):
            failures.append("bot did not stay silent after escalation")

    return failures


def run_dialogues_live(
    *,
    only_demo: bool = False,
    model_override: str | None = None,
    delay_seconds: float = 4.5,
    dialogue_ids: set[int] | None = None,
) -> int:
    dialogues: list[dict[str, Any]] = json.loads(DIALOGUES_PATH.read_text(encoding="utf-8"))
    if dialogue_ids:
        dialogues = [d for d in dialogues if d["id"] in dialogue_ids]
    elif only_demo:
        # 5 representative scenarios: RU surzhyk, KZ FAQ, RU booking, RU bargaining, RU photo
        demo_ids = {1, 2, 3, 8, 10}
        dialogues = [d for d in dialogues if d["id"] in demo_ids]

    passed = 0
    failed = 0
    model_used = model_override or load_settings().gemini_model
    print(
        f"=== Живой прогон ({len(dialogues)} диалогов, модель: {model_used}, пауза: {delay_seconds}с) ===\n",
        flush=True,
    )

    request_idx = 0
    for case in dialogues:
        with tempfile.TemporaryDirectory() as tmp_dir:
            agent, _, _, model_used = _build_live_agent(
                db_path=Path(tmp_dir) / "bot.db",
                leads_path=Path(tmp_dir) / "leads.json",
                model_override=model_override,
            )
            user = case["user"]
            print(f"[{case['id']:02d}] {case['name']}", flush=True)
            last_res = None
            for turn in case["turns"]:
                if request_idx > 0 and delay_seconds > 0:
                    time.sleep(delay_seconds)
                request_idx += 1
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
                prefix = f"[{turn['media_type']}] " if turn.get("has_media") else ""
                print(f"  Клиент: {prefix}{turn['text']}", flush=True)
                last_res = agent.handle_message(msg)
                print(
                    f"  Бот   ({last_res.detected_lang} | {last_res.intent} | "
                    f"lead={bool(last_res.lead_created)} | esc={bool(last_res.escalation_alert)}): "
                    f"{last_res.reply_text}",
                    flush=True,
                )
                if last_res.validation_notes:
                    print(f"  Guards: {', '.join(last_res.validation_notes)}", flush=True)

            muted_followup = None
            if case["expected"].get("check_mute_after"):
                muted_followup = agent.handle_message(
                    IncomingMessage(user_id=user["user_id"], text="Ну что, ответите?")
                )
                print(
                    f"  Проверка молчания -> is_muted={muted_followup.is_muted}, reply={muted_followup.reply_text}",
                    flush=True,
                )

            errors = _evaluate_dialogue(case, last_res, muted_followup)
            if not errors:
                passed += 1
                print("  Итог: PASS\n", flush=True)
            else:
                failed += 1
                print(f"  Итог: FAIL ({'; '.join(errors)})\n", flush=True)

    print(f"=== Итого: {passed}/{len(dialogues)} PASS, {failed} FAIL ===", flush=True)
    return 0 if failed == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI для тестирования ИИ-администратора.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Прогнать 5 демо-сценариев (RU, KZ, запись, торг, фото) на живой Gemini.",
    )
    parser.add_argument(
        "--run-dialogues",
        action="store_true",
        help="Прогнать все 15 тестовых диалогов из tests/dialogues.json на живой Gemini.",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Список ID диалогов через запятую (например, 1,4,12) для выборочного живого прогона.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Переопределить модель Gemini (по умолчанию из GEMINI_MODEL в .env).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.5,
        help="Пауза в секундах между запросами к Gemini (по умолчанию 4.5с для Free Tier 15 RPM).",
    )
    args = parser.parse_args()

    selected_ids: set[int] | None = None
    if args.ids:
        selected_ids = {int(tok.strip()) for tok in args.ids.split(",") if tok.strip()}

    if args.run_dialogues or selected_ids:
        raise SystemExit(
            run_dialogues_live(
                only_demo=False,
                model_override=args.model,
                delay_seconds=args.delay,
                dialogue_ids=selected_ids,
            )
        )
    if args.demo:
        raise SystemExit(
            run_dialogues_live(
                only_demo=True, model_override=args.model, delay_seconds=args.delay
            )
        )
    run_interactive(model_override=args.model)


if __name__ == "__main__":
    main()
