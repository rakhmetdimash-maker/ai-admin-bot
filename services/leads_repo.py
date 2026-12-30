"""Leads repository backed by Google Sheets (Leads worksheet) or mock JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gspread
from google.oauth2.service_account import Credentials
from pydantic import BaseModel

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
]

LEADS_HEADERS = [
    "Дата/время",
    "Канал",
    "Имя",
    "Телефон",
    "Услуга",
    "Желаемое время",
    "Статус",
]


class LeadsRepoError(RuntimeError):
    """Raised when a lead cannot be persisted to the target backend."""


class LeadRecord(BaseModel):
    created_at: str
    channel: str
    user_id: str = ""
    name: str
    phone: str
    service: str
    preferred_time: str
    status: str = "Новая"

    def to_sheet_row(self) -> list[str]:
        return [
            self.created_at,
            self.channel,
            self.name,
            self.phone,
            self.service,
            self.preferred_time,
            self.status,
        ]


class LeadsRepository:
    """Appends completed leads to Google Sheets (`Leads`) or `data/mock_leads.json`."""

    def __init__(
        self,
        *,
        use_mock: bool = True,
        mock_leads_path: Path | str = Path("data/mock_leads.json"),
        spreadsheet_id: str = "",
        credentials_file: Path | str = Path("service_account.json"),
    ) -> None:
        self.use_mock = use_mock
        self.mock_leads_path = Path(mock_leads_path)
        self.spreadsheet_id = spreadsheet_id
        self.credentials_file = Path(credentials_file)
        self._gspread_client: gspread.Client | None = None
        self._headers_ensured: bool = False

    def save_lead(self, lead: LeadRecord) -> None:
        if self.use_mock:
            self._save_mock(lead)
        else:
            self._save_sheet(lead)

    def list_mock_leads(self) -> list[dict[str, Any]]:
        if not self.mock_leads_path.exists():
            return []
        raw = self.mock_leads_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        return data if isinstance(data, list) else []

    def _save_mock(self, lead: LeadRecord) -> None:
        try:
            self.mock_leads_path.parent.mkdir(parents=True, exist_ok=True)
            leads = self.list_mock_leads()
            leads.append(lead.model_dump())
            tmp_path = self.mock_leads_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(leads, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.mock_leads_path)
        except Exception as exc:
            raise LeadsRepoError(
                f"Failed to write mock lead to {self.mock_leads_path}: {exc}"
            ) from exc

    def _get_worksheet(self, *, force_reauth: bool = False) -> gspread.Worksheet:
        if force_reauth or self._gspread_client is None:
            creds = Credentials.from_service_account_file(
                str(self.credentials_file), scopes=SCOPES
            )
            self._gspread_client = gspread.authorize(creds)
        sheet = self._gspread_client.open_by_key(self.spreadsheet_id)
        return sheet.worksheet("Leads")

    def _save_sheet(self, lead: LeadRecord) -> None:
        if not self.spreadsheet_id:
            raise LeadsRepoError("GOOGLE_SHEETS_ID is not configured.")
        if not self.credentials_file.exists():
            raise LeadsRepoError(
                f"Google credentials file not found: {self.credentials_file}"
            )
        try:
            try:
                ws = self._get_worksheet()
            except Exception:
                ws = self._get_worksheet(force_reauth=True)
            if not self._headers_ensured:
                if not ws.row_values(1):
                    ws.append_row(LEADS_HEADERS, value_input_option="USER_ENTERED")
                self._headers_ensured = True
            ws.append_row(lead.to_sheet_row(), value_input_option="USER_ENTERED")
        except Exception as exc:
            raise LeadsRepoError(
                f"Failed to append lead to Google Sheets: {exc}"
            ) from exc
