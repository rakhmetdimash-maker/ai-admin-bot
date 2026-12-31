# AI Admin Bot 

Лёгкий и модульный ИИ-администратор на Python 3.11+: отвечает клиентам 24/7 на русском и казахском строго по базе знаний, собирает заявки в Google Таблицу (или локальный mock JSON) и мгновенно уведомляет владельца в Telegram.

## Архитектура (3 изолированных слоя)

```text
core/        — бизнес-логика, Pydantic-схемы, промпт, кодовые валидаторы, SQLite-память и агент
services/    — база знаний (Prices + FAQ, TTL-кэш 5 мин) и репозиторий лидов (Google Sheets / mock JSON)
channels/    — абстрактный BaseChannel + Telegram-бот на aiogram 3 (polling)
```

Слой `core/` не зависит от Telegram — позже можно подключить WhatsApp (Cloud API / Green-API) через новый класс-наследник `BaseChannel`.

## Ключевые правила и защитные механизмы

- **Отдельный черновик заявки** в SQLite (`lead_drafts`), независимый от окна истории (10 сообщений).
- **Кодовые проверки** (`core/validators.py`):
  - нормализация и валидация номеров Казахстана (`+7 7XX ...`, `8 7XX ...`);
  - проверка полноты заявки (`name`, `phone`, `service` из прайса, `preferred_time`);
  - проверка желаемого времени относительно текущей даты/времени в `Asia/Almaty` и графика работы из базы знаний (прошлое время или время вне графика отклоняется с просьбой выбрать другое);
  - проверка всех упомянутых в ответе цен по актуальному прайсу из базы знаний;
  - фильтр запрещённых формулировок «вы записаны / сіз жазылдыңыз» на RU и KZ.
- **Эскалация и режим молчания**: при торге, оценке по фото, жалобе или отсутствии данных в БЗ бот отправляет админу алерт (`user_id`, имя, `@username` или ссылку на профиль, телефон, причину) и замолкает в чате до команды `/resume <user_id>`.
- **Устойчивость к сбоям**: временный сбой LLM или Google Sheets **не включает** молчание — клиент получает вежливый fallback-ответ, а админ — технический алерт.
- **Защита от дублей и ретраи**: единая таблица `lead_submissions` в SQLite блокирует повторные заявки в окне дедупликации и хранит неотправленные (`pending`) лиды для повторной отправки.

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Заполните `.env` (ключи и токены **не коммитить**):

- `TELEGRAM_BOT_TOKEN` — токен от `@BotFather`
- `ADMIN_CHAT_ID` — ваш Telegram ID для карточек заявок, алертов и админ-команд
- `GEMINI_API_KEY` — ключ Google AI Studio
- `GEMINI_MODEL` — модель Gemini (по умолчанию `gemini-3.5-flash-lite`)
- `USE_MOCK_SHEETS=true` — работа с локальными `data/mock_kb.json` и `data/mock_leads.json`

### Запуск Telegram-бота

```bash
python main.py
```

### Команды администратора (только для `ADMIN_CHAT_ID`)

- `/reload` — принудительно обновить кэш прайса и FAQ из базы знаний
- `/resume <user_id>` (или `/unmute <user_id>`) — вернуть бота в диалог после эскалации
- `/muted` — список чатов на паузе
- `/retry_leads` — повторно отправить заявки со статусом `pending`

### Подключение Google Sheets (`USE_MOCK_SHEETS=false`)

1. Создайте сервисный аккаунт в Google Cloud, скачайте JSON-ключ как `service_account.json` (файл в `.gitignore`) и выдайте ему права редактора на вашу Google Таблицу.
2. Укажите `GOOGLE_SHEETS_ID` и `USE_MOCK_SHEETS=false` в `.env`.
3. Создайте три листа в таблице:
   - **`Prices`**: `service_ru`, `service_kz`, `price_kzt`, `price_label`, `duration`, `notes`
   - **`FAQ`**: `topic`, `question_ru`, `answer_ru`, `question_kz`, `answer_kz` (в записи с `topic=schedule` укажите график, например `09:00–21:00`)
   - **`Leads`**: `Дата/время`, `Канал`, `Имя`, `Телефон`, `Услуга`, `Желаемое время`, `Статус`

## Тестирование

### 1. Автотесты (`pytest`, без API-ключа — на фейковой LLM)

```bash
pip install -r requirements-dev.txt
pytest -v
```

Покрывает все 15 тестовых диалогов из `tests/dialogues.json`, кодовые валидаторы, черновик, защиту от дублей, ретраи, молчание/возврат, fallback при сбоях и TTL-кэш БЗ.

### 2. Интерактивный чат и живой прогон на Gemini (`scripts/chat_cli.py`)

```bash
# Интерактивный режим в терминале
python scripts/chat_cli.py

# 5 демо-сценариев (RU, KZ, запись, торг, фото) на живой Gemini
python scripts/chat_cli.py --demo

# Живой прогон всех 15 диалогов на настоящей Gemini
python scripts/chat_cli.py --run-dialogues
```
