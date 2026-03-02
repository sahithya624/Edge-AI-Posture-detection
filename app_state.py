"""Persistent auth and patient profile state for the web app."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional

from werkzeug.security import check_password_hash, generate_password_hash


@dataclass
class UserRecord:
    username: str
    role: str
    password_hash: str


@dataclass
class PatientProfile:
    profile_id: str
    name: str
    neck_threshold_deg: float
    spine_threshold_deg: float
    shoulder_diff_threshold_px: float
    immobility_threshold_sec: int
    alert_cooldown_sec: int
    escalation_persist_sec: int


class AppState:
    """Simple JSON-backed state for users and patient profiles."""

    def __init__(
        self,
        path: Path,
        admin_username: str,
        admin_password: str,
        caregiver_username: str,
        caregiver_password: str,
    ) -> None:
        self.path = path
        self._lock = Lock()
        self._data = self._load_or_create(
            admin_username=admin_username,
            admin_password=admin_password,
            caregiver_username=caregiver_username,
            caregiver_password=caregiver_password,
        )

    def _default_data(
        self,
        admin_username: str,
        admin_password: str,
        caregiver_username: str,
        caregiver_password: str,
    ) -> Dict[str, object]:
        return {
            "users": [
                asdict(
                    UserRecord(
                        username=admin_username,
                        role="admin",
                        password_hash=generate_password_hash(admin_password),
                    )
                ),
                asdict(
                    UserRecord(
                        username=caregiver_username,
                        role="caregiver",
                        password_hash=generate_password_hash(caregiver_password),
                    )
                ),
            ],
            "profiles": [
                asdict(
                    PatientProfile(
                        profile_id="default",
                        name="Default Patient",
                        neck_threshold_deg=30.0,
                        spine_threshold_deg=20.0,
                        shoulder_diff_threshold_px=45.0,
                        immobility_threshold_sec=45 * 60,
                        alert_cooldown_sec=300,
                        escalation_persist_sec=300,
                    )
                )
            ],
            "active_profile_id": "default",
        }

    def _load_or_create(
        self,
        admin_username: str,
        admin_password: str,
        caregiver_username: str,
        caregiver_password: str,
    ) -> Dict[str, object]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            data = self._default_data(
                admin_username=admin_username,
                admin_password=admin_password,
                caregiver_username=caregiver_username,
                caregiver_password=caregiver_password,
            )
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
            return data

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            raw = self._default_data(
                admin_username=admin_username,
                admin_password=admin_password,
                caregiver_username=caregiver_username,
                caregiver_password=caregiver_password,
            )
            self.path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
            return raw

        if "users" not in raw or not isinstance(raw["users"], list):
            raw["users"] = []
        if "profiles" not in raw or not isinstance(raw["profiles"], list):
            raw["profiles"] = []
        raw["profiles"] = [self._normalize_profile_dict(p, idx) for idx, p in enumerate(raw["profiles"])]
        if not raw["profiles"]:
            raw["profiles"] = self._default_data(
                admin_username=admin_username,
                admin_password=admin_password,
                caregiver_username=caregiver_username,
                caregiver_password=caregiver_password,
            )["profiles"]
        if "active_profile_id" not in raw:
            raw["active_profile_id"] = raw["profiles"][0]["profile_id"]

        usernames = {u.get("username") for u in raw["users"] if isinstance(u, dict)}
        if admin_username not in usernames:
            raw["users"].append(
                asdict(
                    UserRecord(
                        username=admin_username,
                        role="admin",
                        password_hash=generate_password_hash(admin_password),
                    )
                )
            )
        if caregiver_username not in usernames:
            raw["users"].append(
                asdict(
                    UserRecord(
                        username=caregiver_username,
                        role="caregiver",
                        password_hash=generate_password_hash(caregiver_password),
                    )
                )
            )

        self.path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        return raw

    @staticmethod
    def _normalize_profile_dict(profile: object, index: int) -> Dict[str, object]:
        p = profile if isinstance(profile, dict) else {}
        def as_float(value: object, default: float) -> float:
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        def as_int(value: object, default: int) -> int:
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        return {
            "profile_id": str(p.get("profile_id") or f"profile-{index+1}"),
            "name": str(p.get("name") or f"Patient {index+1}"),
            "neck_threshold_deg": as_float(p.get("neck_threshold_deg"), 30.0),
            "spine_threshold_deg": as_float(p.get("spine_threshold_deg"), 20.0),
            "shoulder_diff_threshold_px": as_float(p.get("shoulder_diff_threshold_px"), 45.0),
            "immobility_threshold_sec": as_int(p.get("immobility_threshold_sec"), 45 * 60),
            "alert_cooldown_sec": as_int(p.get("alert_cooldown_sec"), 300),
            "escalation_persist_sec": as_int(p.get("escalation_persist_sec"), 300),
        }

    def _persist(self) -> None:
        self.path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def authenticate(self, username: str, password: str) -> Optional[Dict[str, str]]:
        with self._lock:
            users = self._data.get("users", [])
            for user in users:
                if user.get("username") == username and check_password_hash(
                    user.get("password_hash", ""), password
                ):
                    return {"username": user["username"], "role": user.get("role", "caregiver")}
        return None

    def list_profiles(self) -> List[PatientProfile]:
        with self._lock:
            profiles = self._data.get("profiles", [])
            return [PatientProfile(**p) for p in profiles]

    def get_active_profile(self) -> PatientProfile:
        with self._lock:
            active_id = self._data.get("active_profile_id")
            profiles = self._data.get("profiles", [])
            for p in profiles:
                if p.get("profile_id") == active_id:
                    return PatientProfile(**p)
            first = PatientProfile(**profiles[0])
            self._data["active_profile_id"] = first.profile_id
            self._persist()
            return first

    def set_active_profile(self, profile_id: str) -> bool:
        with self._lock:
            profiles = self._data.get("profiles", [])
            if any(p.get("profile_id") == profile_id for p in profiles):
                self._data["active_profile_id"] = profile_id
                self._persist()
                return True
            return False

    def upsert_profile(self, profile: PatientProfile) -> None:
        with self._lock:
            profiles = self._data.get("profiles", [])
            replaced = False
            for i, existing in enumerate(profiles):
                if existing.get("profile_id") == profile.profile_id:
                    profiles[i] = asdict(profile)
                    replaced = True
                    break
            if not replaced:
                profiles.append(asdict(profile))
            self._data["profiles"] = profiles
            if not self._data.get("active_profile_id"):
                self._data["active_profile_id"] = profile.profile_id
            self._persist()
