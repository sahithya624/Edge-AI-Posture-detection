"""Flask web app for Edge-AI Smart Bed with auth, analytics, and reporting."""

from __future__ import annotations

import atexit
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from functools import wraps
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, redirect, render_template, request, session, url_for

from app_state import AppState, PatientProfile
from camera import Camera
from pose_detector import PoseDetector
from posture_classifier import PostureClassifier
from reporting import recommendations_from_causes, render_session_csv, render_session_pdf
from risk_analyzer import RiskAnalyzer, RiskResult
from supabase_client import SupabaseClient
from ui import render


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _safe_next(target: str) -> str:
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return url_for("dashboard")


def _profile_id_from_name(name: str) -> str:
    raw = re.sub(r"[^a-z0-9]+", "-", name.strip().lower())
    raw = raw.strip("-")
    return raw or f"profile-{int(time.time())}"


def _to_float(value: str, default: float) -> float:
    try:
        return float(value)
    except ValueError:
        return default


def _to_int(value: str, default: int) -> int:
    try:
        return int(value)
    except ValueError:
        return default


@dataclass
class AlertEvent:
    timestamp: str
    posture: str
    status: str
    risk_reason: str
    medical_impact: str
    synced_to_supabase: bool


@dataclass
class EscalationEvent:
    timestamp: str
    posture: str
    risk_reason: str
    persisted_seconds: int
    channel: str
    delivered: bool


@dataclass
class TelemetrySample:
    timestamp: int
    posture: str
    risky: bool


class MonitorService:
    """Runs posture monitoring and exposes live status, analytics, and reports."""

    def __init__(self, state: AppState) -> None:
        load_dotenv()
        self.state = state

        self.camera = Camera(
            index=_env_int("CAMERA_INDEX", 0),
            width=_env_int("FRAME_WIDTH", 1280),
            height=_env_int("FRAME_HEIGHT", 720),
            fps=_env_int("TARGET_FPS", 30),
        )
        self.detector = PoseDetector()
        self.classifier = PostureClassifier()
        self.analyzer = RiskAnalyzer(
            neck_threshold_deg=_env_float("NECK_RISK_THRESHOLD", 30),
            spine_threshold_deg=_env_float("SPINE_RISK_THRESHOLD", 20),
            shoulder_diff_threshold_px=_env_float("SHOULDER_COMPRESS_PX", 45),
            immobility_threshold_sec=_env_int("IMMOBILITY_SECONDS", 45 * 60),
        )
        self.supabase = SupabaseClient.from_env()

        self.event_history_limit = _env_int("DASHBOARD_EVENT_HISTORY_LIMIT", 30)
        self.analytics_sample_period_sec = max(1, _env_int("ANALYTICS_SAMPLE_PERIOD_SECONDS", 5))
        self.analytics_retention_sec = max(
            24 * 3600, _env_int("ANALYTICS_RETENTION_SECONDS", 8 * 24 * 3600)
        )
        self.risk_event_retention_sec = max(
            24 * 3600, _env_int("RISK_EVENT_RETENTION_SECONDS", 30 * 24 * 3600)
        )
        self.escalation_cooldown_sec = _env_int("ESCALATION_COOLDOWN_SECONDS", 30 * 60)
        self.escalation_webhook_url = os.getenv("ESCALATION_WEBHOOK_URL", "").strip()
        self.escalation_channel = os.getenv("ESCALATION_CHANNEL", "webhook").strip() or "webhook"

        self.last_alert_time = 0.0
        self.last_event_key = ""
        self.current_risk_key = ""
        self.current_risk_started_ts = 0.0
        self.last_escalation_time = 0.0
        self.last_sample_ts = 0.0

        self.session_start = datetime.now(timezone.utc)
        self.total_samples = 0
        self.total_risky_samples = 0
        self.posture_counts: Counter[str] = Counter()
        self.risk_cause_counts: Counter[str] = Counter()
        self.total_risk_events = 0

        self.latest_frame_jpeg: Optional[bytes] = None
        self.latest_posture = "Unknown"
        self.latest_fps = 0.0
        self.latest_profile_name = "Default Patient"
        self.latest_profile_id = "default"
        self.camera_signal_ok = True
        self.latest_risk = self._neutral_risk(
            reason="No subject detected",
            impact="Monitoring",
        )
        self.last_valid_risk = self.latest_risk
        self.alert_events: List[AlertEvent] = []
        self.escalation_events: List[EscalationEvent] = []
        self.risk_event_archive: Deque[AlertEvent] = deque()
        self.timeline_samples: Deque[TelemetrySample] = deque()

        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.latest_frame_jpeg = self._render_camera_unavailable_frame()

    @staticmethod
    def _neutral_risk(reason: str, impact: str) -> RiskResult:
        return RiskResult(
            posture="Unknown",
            status="Correct",
            risk_reason=reason,
            medical_impact=impact,
            neck_angle=0.0,
            spine_deviation=0.0,
            shoulder_diff=0.0,
            immobile_seconds=0,
        )

    def _render_camera_unavailable_frame(self) -> bytes:
        h = max(240, int(self.camera.height))
        w = max(320, int(self.camera.width))
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(
            canvas,
            "Camera signal unavailable",
            (22, 52),
            cv2.FONT_HERSHEY_DUPLEX,
            1.0,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Check camera privacy shutter and close other camera apps.",
            (22, 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (190, 214, 236),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Backend: "
            f"{self.camera.backend_used}  "
            f"FourCC: {self.camera.fourcc_used}  "
            f"Resolution: {self.camera.width}x{self.camera.height}",
            (22, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (160, 190, 215),
            1,
            cv2.LINE_AA,
        )
        ok_jpeg, buffer = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok_jpeg:
            return buffer.tobytes()
        return b""

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, name="monitor-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.camera.release()
        try:
            self.detector.close()
        except Exception:
            pass

    def _apply_profile(self, profile: PatientProfile) -> None:
        self.analyzer.neck_threshold_deg = profile.neck_threshold_deg
        self.analyzer.spine_threshold_deg = profile.spine_threshold_deg
        self.analyzer.shoulder_diff_threshold_px = profile.shoulder_diff_threshold_px
        self.analyzer.immobility_threshold_sec = profile.immobility_threshold_sec

    def _append_event(self, risk: RiskResult, synced: bool) -> None:
        now = datetime.now(timezone.utc)
        event = AlertEvent(
            timestamp=now.isoformat(),
            posture=risk.posture,
            status=risk.status,
            risk_reason=risk.risk_reason,
            medical_impact=risk.medical_impact,
            synced_to_supabase=synced,
        )

        with self._state_lock:
            self.total_risk_events += 1
            self.risk_cause_counts[risk.risk_reason] += 1
            self.risk_event_archive.append(event)

            cutoff = int(time.time()) - self.risk_event_retention_sec
            while self.risk_event_archive:
                first = self.risk_event_archive[0]
                ts = int(datetime.fromisoformat(first.timestamp).timestamp())
                if ts >= cutoff:
                    break
                self.risk_event_archive.popleft()

            self.alert_events.insert(0, event)
            if len(self.alert_events) > self.event_history_limit:
                self.alert_events = self.alert_events[: self.event_history_limit]

    def _append_escalation(self, risk: RiskResult, persisted_seconds: int, delivered: bool) -> None:
        event = EscalationEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            posture=risk.posture,
            risk_reason=risk.risk_reason,
            persisted_seconds=persisted_seconds,
            channel=self.escalation_channel,
            delivered=delivered,
        )
        with self._state_lock:
            self.escalation_events.insert(0, event)
            self.escalation_events = self.escalation_events[:20]

    def _maybe_sample(self, now_ts: float, posture: str, risky: bool) -> None:
        if now_ts - self.last_sample_ts < self.analytics_sample_period_sec:
            return

        self.last_sample_ts = now_ts
        sample = TelemetrySample(timestamp=int(now_ts), posture=posture, risky=risky)

        with self._state_lock:
            self.timeline_samples.append(sample)
            self.total_samples += 1
            if risky:
                self.total_risky_samples += 1
            self.posture_counts[posture] += 1

            cutoff = int(now_ts) - self.analytics_retention_sec
            while self.timeline_samples and self.timeline_samples[0].timestamp < cutoff:
                self.timeline_samples.popleft()

    def _trigger_escalation(self, risk: RiskResult, profile: PatientProfile, persisted_seconds: int) -> bool:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "channel": self.escalation_channel,
            "profile_id": profile.profile_id,
            "profile_name": profile.name,
            "posture": risk.posture,
            "status": risk.status,
            "risk_reason": risk.risk_reason,
            "medical_impact": risk.medical_impact,
            "persisted_seconds": persisted_seconds,
        }

        if not self.escalation_webhook_url:
            return False

        req = urllib_request.Request(
            self.escalation_webhook_url,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib_request.urlopen(req, timeout=5):
                return True
        except (urllib_error.URLError, TimeoutError, ValueError):
            return False

    def _maybe_escalate(self, now_ts: float, risk: RiskResult, profile: PatientProfile) -> None:
        if risk.status != "Risky":
            self.current_risk_key = ""
            self.current_risk_started_ts = 0.0
            return

        key = f"{profile.profile_id}|{risk.posture}|{risk.risk_reason}"
        if key != self.current_risk_key:
            self.current_risk_key = key
            self.current_risk_started_ts = now_ts

        persisted = int(now_ts - self.current_risk_started_ts)
        if persisted < profile.escalation_persist_sec:
            return
        if now_ts - self.last_escalation_time < self.escalation_cooldown_sec:
            return

        delivered = self._trigger_escalation(risk=risk, profile=profile, persisted_seconds=persisted)
        self.last_escalation_time = now_ts
        self._append_escalation(risk=risk, persisted_seconds=persisted, delivered=delivered)

    def _run_loop(self) -> None:
        prev_ts = time.time()

        while not self._stop_event.is_set():
            ok, frame = self.camera.read()
            if not ok:
                placeholder = self._render_camera_unavailable_frame()
                with self._state_lock:
                    self.latest_frame_jpeg = placeholder or self.latest_frame_jpeg
                    self.latest_posture = "Unknown"
                    self.latest_fps = 0.0
                    self.camera_signal_ok = False
                    self.latest_risk = self._neutral_risk(
                        reason="Camera signal unavailable",
                        impact="Monitoring paused until camera feed is restored",
                    )
                time.sleep(0.05)
                continue

            now_ts = time.time()
            fps = 1.0 / max(1e-6, now_ts - prev_ts)
            prev_ts = now_ts

            if not self.camera.signal_is_valid(frame):
                placeholder = self._render_camera_unavailable_frame()
                with self._state_lock:
                    self.latest_frame_jpeg = placeholder or self.latest_frame_jpeg
                    self.latest_posture = "Unknown"
                    self.latest_fps = fps
                    self.camera_signal_ok = False
                    self.latest_risk = self._neutral_risk(
                        reason="Corrupted camera frame",
                        impact="Monitoring paused until clean camera signal is restored",
                    )
                time.sleep(0.03)
                continue

            keypoints = self.detector.detect(frame)
            posture = "Unknown"
            risk = self._neutral_risk(
                reason="No subject detected",
                impact="Monitoring",
            )
            synced = False
            active_profile = self.state.get_active_profile()
            self._apply_profile(active_profile)

            if keypoints:
                posture = self.classifier.classify(keypoints)
                risk = self.analyzer.analyze(posture, keypoints)
                self.last_valid_risk = risk

                if risk.status == "Risky":
                    event_key = f"{risk.posture}|{risk.risk_reason}"
                    should_log_event = event_key != self.last_event_key
                    if should_log_event:
                        self.last_event_key = event_key

                    if now_ts - self.last_alert_time > active_profile.alert_cooldown_sec:
                        self.last_alert_time = now_ts
                        synced = self.supabase.push_alert(
                            posture=risk.posture,
                            status=risk.status,
                            risk_reason=risk.risk_reason,
                        )
                        should_log_event = True

                    if should_log_event:
                        self._append_event(risk=risk, synced=synced)
                else:
                    self.last_event_key = ""

                self._maybe_escalate(now_ts=now_ts, risk=risk, profile=active_profile)
            else:
                self.current_risk_key = ""
                self.current_risk_started_ts = 0.0

            self._maybe_sample(now_ts=now_ts, posture=posture, risky=risk.status == "Risky")

            view = render(
                frame=frame,
                keypoints=keypoints or {},
                posture=posture,
                risk=risk,
                fps=fps,
                connected=self.supabase.enabled,
            )

            ok_jpeg, buffer = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok_jpeg:
                continue

            with self._state_lock:
                self.latest_frame_jpeg = buffer.tobytes()
                self.latest_posture = posture
                self.latest_risk = risk
                self.latest_fps = fps
                self.latest_profile_name = active_profile.name
                self.latest_profile_id = active_profile.profile_id
                self.camera_signal_ok = True

        self.camera.release()
        self.detector.close()

    def get_latest_frame(self) -> Optional[bytes]:
        with self._state_lock:
            return self.latest_frame_jpeg

    def get_status_payload(self) -> Dict[str, Any]:
        with self._state_lock:
            risk = self.latest_risk
            events = [asdict(e) for e in self.alert_events]
            escalations = [asdict(e) for e in self.escalation_events]

        active_profile = self.state.get_active_profile()
        return {
            "posture": self.latest_posture,
            "fps": round(self.latest_fps, 1),
            "supabase_connected": self.supabase.enabled,
            "camera_signal_ok": self.camera_signal_ok,
            "active_profile": {
                "profile_id": active_profile.profile_id,
                "name": active_profile.name,
                "neck_threshold_deg": active_profile.neck_threshold_deg,
                "spine_threshold_deg": active_profile.spine_threshold_deg,
                "shoulder_diff_threshold_px": active_profile.shoulder_diff_threshold_px,
                "immobility_threshold_sec": active_profile.immobility_threshold_sec,
                "alert_cooldown_sec": active_profile.alert_cooldown_sec,
                "escalation_persist_sec": active_profile.escalation_persist_sec,
            },
            "risk": {
                "posture": risk.posture,
                "status": risk.status,
                "risk_reason": risk.risk_reason,
                "medical_impact": risk.medical_impact,
                "neck_angle": round(risk.neck_angle, 1),
                "spine_deviation": round(risk.spine_deviation, 1),
                "shoulder_diff": round(risk.shoulder_diff, 1),
                "immobile_seconds": risk.immobile_seconds,
            },
            "recent_events": events,
            "recent_escalations": escalations,
        }

    def get_analytics_payload(self, range_key: str) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        with self._state_lock:
            samples = list(self.timeline_samples)
            events = list(self.risk_event_archive)

        if range_key == "weekly":
            window_start = now - timedelta(days=7)
            bucket_start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc) - timedelta(days=6)
            bucket_count = 7
            bucket_seconds = 24 * 3600
            labels = [(bucket_start + timedelta(days=i)).strftime("%b %d") for i in range(bucket_count)]
        else:
            range_key = "daily"
            window_start = now - timedelta(hours=24)
            this_hour = now.replace(minute=0, second=0, microsecond=0)
            bucket_start = this_hour - timedelta(hours=23)
            bucket_count = 24
            bucket_seconds = 3600
            labels = [(bucket_start + timedelta(hours=i)).strftime("%H:%M") for i in range(bucket_count)]

        posture_seconds: Dict[str, int] = defaultdict(int)
        risk_bucket_seconds = [0 for _ in range(bucket_count)]
        for sample in samples:
            ts_dt = datetime.fromtimestamp(sample.timestamp, tz=timezone.utc)
            if ts_dt < window_start:
                continue
            posture_seconds[sample.posture] += self.analytics_sample_period_sec
            if sample.risky:
                idx = int((ts_dt - bucket_start).total_seconds() // bucket_seconds)
                if 0 <= idx < bucket_count:
                    risk_bucket_seconds[idx] += self.analytics_sample_period_sec

        posture_distribution = {
            posture: round(seconds / 60.0, 1) for posture, seconds in sorted(posture_seconds.items())
        }
        risk_minutes = [round(s / 60.0, 1) for s in risk_bucket_seconds]

        nightly_labels: List[str] = []
        nightly_values: List[int] = []
        if range_key == "weekly":
            week_start = now.date() - timedelta(days=now.weekday())
            base_start = week_start - timedelta(weeks=3)
            nightly_labels = [
                f"Wk of {(base_start + timedelta(weeks=i)).strftime('%m/%d')}" for i in range(4)
            ]
            counts = [0, 0, 0, 0]
            for event in events:
                dt = datetime.fromisoformat(event.timestamp)
                night_date = self._night_bucket_date(dt)
                if night_date is None:
                    continue
                slot = int((night_date - base_start).days // 7)
                if 0 <= slot < 4:
                    counts[slot] += 1
            nightly_values = counts
        else:
            base = now.date() - timedelta(days=6)
            nightly_labels = [(base + timedelta(days=i)).strftime("%b %d") for i in range(7)]
            counts = [0, 0, 0, 0, 0, 0, 0]
            for event in events:
                dt = datetime.fromisoformat(event.timestamp)
                night_date = self._night_bucket_date(dt)
                if night_date is None:
                    continue
                slot = (night_date - base).days
                if 0 <= slot < 7:
                    counts[slot] += 1
            nightly_values = counts

        return {
            "range": range_key,
            "posture_distribution": posture_distribution,
            "risk_minutes_series": {"labels": labels, "values": risk_minutes},
            "nightly_risk_count": {"labels": nightly_labels, "values": nightly_values},
        }

    @staticmethod
    def _night_bucket_date(dt: datetime) -> Optional[datetime.date]:
        if dt.hour >= 20:
            return dt.date()
        if dt.hour < 8:
            return (dt - timedelta(days=1)).date()
        return None

    def get_session_summary(self) -> Dict[str, Any]:
        with self._state_lock:
            total_samples = self.total_samples
            risky_samples = self.total_risky_samples
            posture_counts = dict(self.posture_counts)
            cause_counts = dict(self.risk_cause_counts)
            risk_event_count = self.total_risk_events

        total_monitoring_minutes = round(
            (total_samples * self.analytics_sample_period_sec) / 60.0, 1
        )
        risky_minutes = round((risky_samples * self.analytics_sample_period_sec) / 60.0, 1)
        posture_distribution_minutes = {
            posture: round((count * self.analytics_sample_period_sec) / 60.0, 1)
            for posture, count in sorted(posture_counts.items())
        }
        top_risk_causes = dict(Counter(cause_counts).most_common(5))
        recommendations = recommendations_from_causes(top_risk_causes)

        return {
            "session_start": self.session_start.isoformat(),
            "session_end": datetime.now(timezone.utc).isoformat(),
            "total_monitoring_minutes": total_monitoring_minutes,
            "risky_minutes": risky_minutes,
            "risk_event_count": risk_event_count,
            "posture_distribution_minutes": posture_distribution_minutes,
            "top_risk_causes": top_risk_causes,
            "recommendations": recommendations,
        }


def require_roles(*roles: str):
    def decorator(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            user = session.get("user")
            if not user:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Unauthorized"}), 401
                return redirect(url_for("login", next=request.path))
            if roles and user.get("role") not in roles:
                if request.path.startswith("/api/"):
                    return jsonify({"error": "Forbidden"}), 403
                return redirect(url_for("landing"))
            return fn(*args, **kwargs)

        return wrapped

    return decorator


load_dotenv()
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.secret_key = os.getenv("APP_SECRET_KEY", "replace-this-secret-key")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

app_state = AppState(
    path=Path(os.getenv("APP_STATE_PATH", "data/app_state.json")),
    admin_username=os.getenv("ADMIN_USERNAME", "admin"),
    admin_password=os.getenv("ADMIN_PASSWORD", "admin123"),
    caregiver_username=os.getenv("CAREGIVER_USERNAME", "caregiver"),
    caregiver_password=os.getenv("CAREGIVER_PASSWORD", "caregiver123"),
)
_monitor_lock = threading.Lock()
_monitor: Optional[MonitorService] = None


def get_monitor() -> MonitorService:
    global _monitor
    with _monitor_lock:
        if _monitor is None:
            _monitor = MonitorService(state=app_state)
            _monitor.start()
            atexit.register(stop_monitor)
        return _monitor


def stop_monitor() -> None:
    global _monitor
    with _monitor_lock:
        if _monitor is not None:
            _monitor.stop()
            _monitor = None


@app.context_processor
def inject_template_globals() -> Dict[str, Any]:
    user = session.get("user")
    return {
        "current_year": datetime.now(timezone.utc).year,
        "current_user": user,
        "is_authenticated": bool(user),
        "is_admin": bool(user and user.get("role") == "admin"),
    }


@app.route("/")
def landing() -> str:
    return render_template(
        "index.html",
        page_title="Edge AI | Bedside Posture Intelligence",
        active_page="home",
    )


@app.route("/features")
def features() -> str:
    return render_template(
        "features.html",
        page_title="Edge AI | Features",
        active_page="features",
    )


@app.route("/pricing")
def pricing() -> Response:
    return redirect(url_for("landing"))


@app.route("/about")
def about() -> str:
    return render_template(
        "about.html",
        page_title="Edge AI | About",
        active_page="about",
    )


@app.route("/contact")
def contact() -> Response:
    return redirect(url_for("landing"))


@app.route("/login", methods=["GET", "POST"])
def login() -> Response | str:
    if session.get("user"):
        return redirect(url_for("dashboard"))

    error_message = ""
    next_target = request.args.get("next", "/dashboard")
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        next_target = request.form.get("next", "/dashboard")

        user = app_state.authenticate(username=username, password=password)
        if user:
            session["user"] = user
            return redirect(_safe_next(next_target))
        error_message = "Invalid username or password."

    return render_template(
        "login.html",
        page_title="Edge AI | Login",
        active_page="login",
        error_message=error_message,
        next_target=next_target,
    )


@app.route("/logout")
def logout() -> Response:
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@require_roles("admin", "caregiver")
def dashboard() -> str:
    return render_template(
        "dashboard.html",
        page_title="Edge AI | Dashboard",
        active_page="dashboard",
    )


@app.route("/settings", methods=["GET", "POST"])
@require_roles("admin")
def settings() -> Response | str:
    if request.method == "POST":
        action = request.form.get("action", "")
        if action == "set_active":
            profile_id = request.form.get("profile_id", "").strip()
            app_state.set_active_profile(profile_id)
        elif action == "upsert_profile":
            name = request.form.get("name", "Patient").strip() or "Patient"
            profile_id = request.form.get("profile_id", "").strip() or _profile_id_from_name(name)
            profile = PatientProfile(
                profile_id=profile_id,
                name=name,
                neck_threshold_deg=max(1.0, _to_float(request.form.get("neck_threshold_deg", "30"), 30.0)),
                spine_threshold_deg=max(1.0, _to_float(request.form.get("spine_threshold_deg", "20"), 20.0)),
                shoulder_diff_threshold_px=max(
                    1.0, _to_float(request.form.get("shoulder_diff_threshold_px", "45"), 45.0)
                ),
                immobility_threshold_sec=max(60, _to_int(request.form.get("immobility_threshold_sec", "2700"), 2700)),
                alert_cooldown_sec=max(10, _to_int(request.form.get("alert_cooldown_sec", "300"), 300)),
                escalation_persist_sec=max(
                    60, _to_int(request.form.get("escalation_persist_sec", "300"), 300)
                ),
            )
            app_state.upsert_profile(profile)
            if request.form.get("set_active_after_save") == "1":
                app_state.set_active_profile(profile.profile_id)

        return redirect(url_for("settings"))

    profiles = app_state.list_profiles()
    active = app_state.get_active_profile()
    return render_template(
        "settings.html",
        page_title="Edge AI | Settings",
        active_page="settings",
        profiles=profiles,
        active_profile_id=active.profile_id,
    )


@app.route("/video_feed")
@require_roles("admin", "caregiver")
def video_feed() -> Response:
    def generate():
        monitor = get_monitor()
        while True:
            frame = monitor.get_latest_frame()
            if frame is None:
                time.sleep(0.03)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.03)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.route("/api/status")
@require_roles("admin", "caregiver")
def api_status() -> Response:
    payload = get_monitor().get_status_payload()
    user = session.get("user", {})
    payload["user"] = {"username": user.get("username", ""), "role": user.get("role", "")}
    return jsonify(payload)


@app.route("/api/analytics")
@require_roles("admin", "caregiver")
def api_analytics() -> Response:
    range_key = request.args.get("range", "daily").strip().lower()
    payload = get_monitor().get_analytics_payload(range_key=range_key)
    return jsonify(payload)


@app.route("/api/reports/session-summary")
@require_roles("admin", "caregiver")
def api_session_summary() -> Response:
    return jsonify(get_monitor().get_session_summary())


@app.route("/reports/session.csv")
@require_roles("admin", "caregiver")
def report_csv() -> Response:
    summary = get_monitor().get_session_summary()
    csv_data = render_session_csv(summary)
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=session_report.csv"},
    )


@app.route("/reports/session.pdf")
@require_roles("admin", "caregiver")
def report_pdf() -> Response:
    summary = get_monitor().get_session_summary()
    pdf_data = render_session_pdf(summary)
    return Response(
        pdf_data,
        mimetype="application/pdf",
        headers={"Content-Disposition": "attachment; filename=session_report.pdf"},
    )


@app.route("/health")
def health() -> Response:
    return jsonify({"status": "ok", "service": "edge-ai-web"})


if __name__ == "__main__":
    host = os.getenv("WEB_HOST", "0.0.0.0")
    port = _env_int("WEB_PORT", 8000)
    debug = _env_bool("WEB_DEBUG", False)
    use_reloader = _env_bool("WEB_RELOADER", False)
    app.run(host=host, port=port, debug=debug, use_reloader=use_reloader, threaded=True)
