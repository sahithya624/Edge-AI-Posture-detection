"""Supabase client for alert sync only (no video upload)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from typing import Optional

from supabase import Client, create_client


@dataclass
class AlertPayload:
    posture: str
    status: str
    risk_reason: str
    timestamp: str


class SupabaseClient:
    def __init__(self, url: str, key: str, table: str = "posture_alerts", enabled: bool = True) -> None:
        self.enabled = enabled and bool(url) and bool(key)
        self.table = table
        self.client: Optional[Client] = create_client(url, key) if self.enabled else None

    @classmethod
    def from_env(cls) -> "SupabaseClient":
        url = os.getenv("SUPABASE_URL", "")
        key = os.getenv("SUPABASE_ANON_KEY", "")
        table = os.getenv("SUPABASE_TABLE", "posture_alerts")
        enabled = os.getenv("SUPABASE_ENABLED", "1") == "1"
        return cls(url=url, key=key, table=table, enabled=enabled)

    def push_alert(self, posture: str, status: str, risk_reason: str) -> bool:
        if not self.enabled or self.client is None:
            return False

        payload = AlertPayload(
            posture=posture,
            status=status,
            risk_reason=risk_reason,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        try:
            self.client.table(self.table).insert(payload.__dict__).execute()
            return True
        except Exception:
            return False
